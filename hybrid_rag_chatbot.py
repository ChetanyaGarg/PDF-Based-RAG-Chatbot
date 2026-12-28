
import os
from collections import defaultdict

from dotenv import load_dotenv
load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")


# --------------------------------------------------
# 1. INITIALISE GROQ
# --------------------------------------------------

from langchain_groq import ChatGroq

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    max_retries=2
)


# --------------------------------------------------
# 2. LOAD PDF
# --------------------------------------------------

from pypdf import PdfReader

PDF_PATH = "kartik.pdf"

reader = PdfReader(PDF_PATH)

text = "\n".join(
    page.extract_text() or ""
    for page in reader.pages
)

if not text.strip():
    raise ValueError("No readable text found in PDF.")


# --------------------------------------------------
# 3. TEXT CHUNKING
# --------------------------------------------------

def make_chunks(text, chunk_size=100, chunk_overlap=20):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    words = text.split()
    chunks = []

    step = chunk_size - chunk_overlap

    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)

    return chunks


chunks = make_chunks(text)

if not chunks:
    raise ValueError("No chunks generated.")

print("Total chunks:", len(chunks))


# --------------------------------------------------
# 4. EMBEDDING MODEL
# --------------------------------------------------

from langchain_huggingface import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


# --------------------------------------------------
# 5. FAISS VECTOR STORE
# --------------------------------------------------

from langchain_community.vectorstores import FAISS

# Store each chunk's original index as metadata
metadatas = [
    {"chunk_id": i}
    for i in range(len(chunks))
]

vector_store = FAISS.from_texts(
    texts=chunks,
    embedding=embedding_model,
    metadatas=metadatas
)

print("Documents stored in FAISS:", vector_store.index.ntotal)


# --------------------------------------------------
# 6. BM25 KEYWORD SEARCH
# --------------------------------------------------

from rank_bm25 import BM25Okapi

tokenized_chunks = [
    chunk.lower().split()
    for chunk in chunks
]

bm25 = BM25Okapi(tokenized_chunks)

print("BM25 index created.")


# --------------------------------------------------
# 7. RECIPROCAL RANK FUSION (RRF)
# --------------------------------------------------

def reciprocal_rank_fusion(
    dense_results,
    sparse_results,
    rrf_constant=60
):

    fused_scores = defaultdict(float)

    # Add FAISS rankings
    for rank, result in enumerate(dense_results, start=1):

        chunk_id = result.metadata["chunk_id"]

        fused_scores[chunk_id] += (
            1 / (rrf_constant + rank)
        )

    # Add BM25 rankings
    for rank, chunk_id in enumerate(sparse_results, start=1):

        fused_scores[chunk_id] += (
            1 / (rrf_constant + rank)
        )

    # Sort chunks by combined RRF score
    ranked_chunks = sorted(
        fused_scores,
        key=lambda chunk_id: fused_scores[chunk_id],
        reverse=True
    )

    return ranked_chunks


# --------------------------------------------------
# 8. HYBRID RAG QUESTION ANSWERING
# --------------------------------------------------

K = 3
RETRIEVAL_CANDIDATES = 5

while True:

    question = input("\nEnter your question (or type exit): ").strip()

    if question.lower() in ("exit", "quit"):
        print("Goodbye!")
        break

    if not question:
        continue

    candidate_count = min(RETRIEVAL_CANDIDATES, len(chunks))

    # ----------------------------------------------
    # A. FAISS SEMANTIC SEARCH
    # ----------------------------------------------

    dense_results = vector_store.similarity_search(
        question,
        k=candidate_count
    )

    # ----------------------------------------------
    # B. BM25 KEYWORD SEARCH
    # ----------------------------------------------

    tokenized_question = question.lower().split()

    bm25_scores = bm25.get_scores(tokenized_question)

    sparse_results = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:candidate_count]

    # ----------------------------------------------
    # C. COMBINE USING RRF
    # ----------------------------------------------

    ranked_chunk_ids = reciprocal_rank_fusion(
        dense_results,
        sparse_results
    )

    # Select the final top K chunks
    selected_chunk_ids = ranked_chunk_ids[:K]

    context = "\n\n".join(
        chunks[i]
        for i in selected_chunk_ids
    )

    print("\nRetrieved chunks:", len(selected_chunk_ids))

    # ----------------------------------------------
    # D. GROQ RELEVANCE CHECK
    # ----------------------------------------------

    relevance_prompt = f"""
    Determine whether the following document context contains
    enough information to answer the user's question.

    Document context:
    {context}

    Question:
    {question}

    Reply with only:
    YES - if the context contains sufficient information.
    NO - if the context does not contain sufficient information.
    """

    relevance = llm.invoke(relevance_prompt).content.strip().upper()

    print("\nAnswer:\n")

    # ----------------------------------------------
    # E. GENERATE ANSWER
    # ----------------------------------------------

    if relevance.startswith("YES"):

        prompt = f"""
        Answer the question using only the document context.

        Document context:
        {context}

        Question:
        {question}
        """

        print("Source: PDF (Hybrid Retrieval)\n")

    else:

        prompt = f"""
        Answer the user's question using your general knowledge.

        Be accurate. If you are uncertain, say so.
        Do not invent personal information about individuals.

        Question:
        {question}
        """

        print("Source: General AI knowledge (Groq)\n")

    # ----------------------------------------------
    # F. STREAM ANSWER
    # ----------------------------------------------

    for chunk in llm.stream(prompt):

        if chunk.content:
            print(chunk.content, end="", flush=True)

    print("\n")

