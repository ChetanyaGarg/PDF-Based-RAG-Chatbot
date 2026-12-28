# PDF-Based RAG Chatbot | LangChain, FAISS, BM25 & Groq

A Python-based **Retrieval-Augmented Generation (RAG)** project that lets users ask questions about their own PDF documents.

This project contains two implementations:

1. **Standard RAG:** Uses FAISS for semantic search to retrieve relevant PDF content.
2. **Hybrid RAG:** Combines FAISS semantic search and BM25 keyword search using Reciprocal Rank Fusion (RRF).

Both implementations use Groq's LLM to generate answers and fall back to general AI knowledge when the document does not contain sufficient information.

## 🚀 Features

- **Custom PDF Support:** Use any PDF document by providing its filename.
- **PDF Text Extraction:** Extracts readable text using PyPDF.
- **Text Chunking:** Splits extracted text into smaller, overlapping chunks.
- **Text Embeddings:** Generates numerical representations using Sentence Transformers.
- **Semantic Search:** Uses FAISS to retrieve chunks based on meaning.
- **Keyword Search:** Uses BM25 to retrieve chunks based on matching words.
- **Hybrid Retrieval:** Combines semantic and keyword search results using RRF.
- **Relevance Checking:** Uses Groq to evaluate whether retrieved content can answer the question.
- **General Knowledge Fallback:** Uses Groq's general knowledge when the PDF cannot answer the question.
- **Streaming Responses:** Displays AI-generated answers incrementally.
- **Local Embeddings:** Generates embeddings locally using the CPU.

## 🧠 Project Implementations

### 1. Standard RAG

File: `rag_chatbot.py`

The standard implementation uses semantic search through FAISS.

**Workflow:**

1. Extract text from the PDF.
2. Divide the text into chunks.
3. Generate embeddings using Sentence Transformers.
4. Store embeddings in FAISS.
5. Convert the user's question into an embedding.
6. Retrieve the three most similar document chunks.
7. Ask Groq whether the retrieved context contains sufficient information.
8. Generate an answer using either PDF context or general AI knowledge.

### 2. Hybrid RAG

File: `hybrid_rag_chatbot.py`

The hybrid implementation combines two retrieval techniques:

- **FAISS:** Finds relevant chunks based on semantic similarity.
- **BM25:** Finds relevant chunks based on keyword matching.

Both retrieval methods produce ranked results. Reciprocal Rank Fusion (RRF) combines these rankings to produce a final list of relevant chunks.

**Workflow:**

1. Extract and chunk the PDF text.
2. Generate embeddings and create a FAISS vector store.
3. Create a BM25 keyword-search index.
4. Retrieve candidate chunks using FAISS and BM25 independently.
5. Combine both rankings using Reciprocal Rank Fusion.
6. Select the top three chunks.
7. Ask Groq to evaluate whether the retrieved context is sufficient.
8. Generate an answer using PDF context or fall back to general AI knowledge.

### Architecture

**Standard RAG**

```text
             USER-PROVIDED PDF
                     |
                     v
               Text Extraction
                     |
                     v
                Text Chunking
                     |
                     v
             Embedding Generation
                     |
                     v
               FAISS Vector Store
                     |
USER QUESTION ------+
       |
       v
 Similarity Search
       |
       v
 Retrieved Chunks
       |
       v
 Groq Relevance Check
       |
       +----------------------+
       |                      |
       v                      v
 Relevant Context      Insufficient Context
       |                      |
       v                      v
 PDF-Based Answer       General AI Answer
       |                      |
       +----------+-----------+
                  |
                  v
             Final Response
```

**Hybrid RAG**

```text
             USER-PROVIDED PDF
                     |
                     v
               Text Extraction
                     |
                     v
                Text Chunking
                     |
          +----------+----------+
          |                     |
          v                     v
    FAISS Vector Store      BM25 Index
          |                     |
          |                     |
USER QUESTION                 |
       |                      |
       v                      v
 Semantic Search         Keyword Search
       |                      |
       +----------+-----------+
                  |
                  v
       Reciprocal Rank Fusion
                  |
                  v
        Top Retrieved Chunks
                  |
                  v
        Groq Relevance Check
                  |
          +-------+-------+
          |               |
          v               v
   Relevant Context  Insufficient Context
          |               |
          v               v
   PDF-Based Answer  General AI Answer
          |               |
          +-------+-------+
                  |
                  v
             Final Response
```

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangChain | LLM integration and RAG workflow |
| Groq API | AI response generation |
| ChatGroq | Connects LangChain with Groq |
| Hugging Face | Provides the embedding model |
| Sentence Transformers | Generates text embeddings |
| FAISS | Vector indexing and semantic search |
| BM25 | Keyword-based retrieval |
| rank-bm25 | BM25 implementation |
| Reciprocal Rank Fusion | Combines retrieval rankings |
| PyPDF | Extracts text from PDF documents |
| python-dotenv | Loads environment variables |

### Models Used

**Large Language Model**
- Model: `openai/gpt-oss-120b`
- Provider: Groq
- Temperature: `0`

**Embedding Model**
- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Runs locally on the CPU.
- Produces 384-dimensional embeddings.

## 📋 Requirements

- Python 3.10 or newer.
- pip installed.
- A Groq API key.
- Internet connection for Groq API requests and the initial embedding model download.
- A PDF document containing extractable text.

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

### 2. Create a Virtual Environment

```bash
python3 -m venv hello
```

Activate it:

**Linux / Debian / Ubuntu**

```bash
source hello/bin/activate
```

**Windows**

```bash
hello\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -U pip
```

Install the required packages:

```bash
pip install langchain langchain-groq langchain-huggingface langchain-community faiss-cpu sentence-transformers pypdf python-dotenv rank-bm25
```

Alternatively, if a `requirements.txt` file is included:

```bash
pip install -r requirements.txt
```

### 4. Configure Your Groq API Key

Create a file named `.env` in the project directory.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get an API key from:

https://console.groq.com/keys

**Important:** Never share your API key or upload your `.env` file to GitHub.

### 5. Provide Your PDF Document

Place the PDF you want to use inside the project directory.

For example:

```text
pdf-rag-chatbot/
│
├── rag_chatbot.py
├── hybrid_rag_chatbot.py
├── research_paper.pdf
├── .env
└── README.md
```

Open the Python file you want to run and locate:

```python
PDF_PATH = "kartik.pdf"
```

Replace it with your own PDF filename:

```python
PDF_PATH = "research_paper.pdf"
```

You can use any PDF filename, provided the file exists at the specified path and contains extractable text.

You can also provide an absolute path.

### 6. Run the Application

**Standard RAG**

```bash
python3 rag_chatbot.py
```

**Hybrid RAG**

```bash
python3 hybrid_rag_chatbot.py
```

Both applications process the selected PDF and start accepting questions.

## 💬 Example Usage

```text
Enter your question (or type exit): What is the main objective of this paper?

Answer:

Source: PDF (Hybrid Retrieval)

[Answer generated using the retrieved PDF context]

Enter your question (or type exit): What is machine learning?

Answer:

Source: General AI knowledge (Groq)

[Answer generated using general model knowledge]

Enter your question (or type exit): exit

Goodbye!
```

*The output above is illustrative. Actual results depend on the supplied PDF and model response.*

## 🔍 Understanding the Core Concepts

### 1. Retrieval-Augmented Generation (RAG)

RAG combines information retrieval with large language models.

Instead of relying entirely on the model's training knowledge, the application retrieves information from an external document and provides it to the model as context.

### 2. Embeddings

Embeddings are numerical representations of text.

They help identify similarities in meaning between a user's question and document chunks.

### 3. FAISS

FAISS is a library developed by Meta for efficient similarity search over vectors.

It retrieves document chunks whose embeddings are closest to the question embedding.

### 4. BM25

BM25 is a keyword-based ranking algorithm.

It ranks documents based on query-term matching, term frequency, inverse document frequency and document length.

### 5. Reciprocal Rank Fusion (RRF)

RRF combines ranked results from multiple retrieval methods.

Rather than combining raw retrieval scores, it uses the positions of documents in their respective rankings.

This allows FAISS and BM25 results to be combined into a single ranking.

### 6. Hybrid RAG

Hybrid RAG combines semantic retrieval and keyword retrieval.

FAISS helps identify relevant content based on meaning, while BM25 helps identify content based on matching terms.

Combining them can improve retrieval when either method alone misses useful information.

### 7. LangChain

LangChain provides components for building applications with language models.

This project uses it to connect the embedding model, FAISS vector store and Groq LLM.

### 8. Groq

Groq provides an API for running large language models.

In this project, Groq evaluates document relevance and generates the final response.

## 🔐 Security and Privacy

- Store your Groq API key in `.env`.
- Never commit `.env` to GitHub.
- Add `.env` to `.gitignore`.
- Do not upload confidential or personal PDF documents to a public repository.
- Retrieved PDF content is sent to Groq when generating document-based answers.
- General AI responses may contain inaccurate information and should be independently verified when accuracy is important.

## ⚠️ Current Limitations

- Supports one PDF document per run.
- Extracts text from PDFs; scanned documents may require OCR.
- Uses fixed-size word-based chunking.
- Both implementations rebuild their indexes every time the application runs.
- FAISS can retrieve nearest chunks even when they are unrelated.
- BM25 currently uses basic whitespace tokenization.
- Groq's relevance classification can make mistakes.
- Hybrid retrieval does not guarantee that the retrieved chunks contain the answer.
- General AI answers are not automatically verified against external sources.
- The PDF filename is configured manually in the Python scripts.

## 🚧 Future Improvements

- [ ] Allow users to enter a PDF filename at runtime.
- [ ] Support multiple PDF documents.
- [ ] Save and reload FAISS vector stores.
- [ ] Add conversational memory for follow-up questions.
- [ ] Improve text chunking.
- [ ] Implement advanced BM25 tokenization.
- [ ] Add reranking for better retrieval accuracy.
- [ ] Improve relevance evaluation.
- [ ] Add OCR support for scanned PDFs.
- [ ] Build a web-based user interface.
- [ ] Display source page numbers and document references.
- [ ] Support additional document formats.

## 🎯 Project Objective

The objective of this project is to understand and implement Retrieval-Augmented Generation using Python, LangChain, vector embeddings, semantic search, keyword retrieval, FAISS, BM25, Reciprocal Rank Fusion and Groq.

It demonstrates how different retrieval techniques can work together with large language models to build an AI-powered document question-answering system.

---

**Built with Python, LangChain, FAISS, BM25, Hugging Face and Groq.**
