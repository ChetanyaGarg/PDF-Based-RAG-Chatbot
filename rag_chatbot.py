
import os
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

vector_store = FAISS.from_texts(
    texts=chunks,
    embedding=embedding_model
)

print("Documents stored:", vector_store.index.ntotal)


# --------------------------------------------------
# 6. RAG QUESTION ANSWERING
# --------------------------------------------------

K = 3

while True:

    question = input("\nEnter your question (or type exit): ").strip()

    if question.lower() in ("exit", "quit"):
        print("Goodbye!")
        break

    if not question:
        continue

    # Retrieve relevant chunks
    results = vector_store.similarity_search_with_score(
        question,
        k=K
    )

    context = "\n\n".join(
        doc.page_content
        for doc, score in results
    )

    # Ask Groq to determine whether the context answers the question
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

    if relevance.startswith("YES"):

        # Answer using PDF context
        prompt = f"""
        Answer the question using only the document context.

        Document context:
        {context}

        Question:
        {question}
        """

        print("Source: PDF\n")

    else:

        # Answer using general AI knowledge
        prompt = f"""
        Answer the user's question using your general knowledge.

        Be accurate. If you are uncertain, say so.
        Do not invent personal information about individuals.

        Question:
        {question}
        """

        print("Source: General AI knowledge (Groq)\n")

    # Stream the answer
    for chunk in llm.stream(prompt):
        if chunk.content:
            print(chunk.content, end="", flush=True)

    print("\n")

