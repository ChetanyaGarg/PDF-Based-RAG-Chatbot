# PDF-Based RAG Chatbot | LangChain, FAISS & Groq

A Python-based **Retrieval-Augmented Generation (RAG)** application that lets users ask questions about their own PDF documents.

The application extracts text from a user-provided PDF, converts it into embeddings, and stores those embeddings in a FAISS vector store for semantic search.

When a user asks a question, the system retrieves relevant information from the PDF and uses Groq's LLM to generate an answer. If the document does not contain sufficient information, it falls back to the LLM's general knowledge.

## 🚀 Features

- **Custom PDF Support:** Use any PDF document by providing its filename.
- **PDF Text Extraction:** Extracts readable text using PyPDF.
- **Text Chunking:** Splits extracted text into smaller, overlapping chunks.
- **Text Embeddings:** Converts text chunks into numerical vectors using Sentence Transformers.
- **Vector Search:** Uses FAISS to retrieve semantically similar document chunks.
- **Retrieval-Augmented Generation:** Supplies retrieved document content to the LLM as context.
- **General Knowledge Fallback:** Uses Groq's general knowledge when the PDF cannot answer the question.
- **Streaming Responses:** Displays AI-generated answers incrementally.
- **Local Embeddings:** Generates embeddings locally using the CPU.

## 🧠 How It Works

The project has two main stages.

### 1. Document Processing

1. The user provides a PDF filename.
2. PyPDF extracts the text from the document.
3. The extracted text is divided into smaller chunks.
4. Sentence Transformers converts the chunks into numerical embeddings.
5. FAISS stores the embeddings for similarity search.

### 2. Question Answering

1. The user enters a question.
2. The embedding model converts the question into a vector.
3. FAISS retrieves the most similar document chunks.
4. Groq evaluates whether the retrieved context contains sufficient information.
5. If the context is relevant, Groq generates an answer using the PDF content.
6. Otherwise, Groq generates an answer using its general knowledge.

### Architecture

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
                     |
USER QUESTION ------+
       |
       v
Question Embedding
       |
       v
  Similarity Search
       |
       v
 Retrieved PDF Chunks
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

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangChain | LLM integration and RAG workflow |
| Groq API | AI response generation |
| ChatGroq | Connects LangChain with Groq |
| Hugging Face | Provides the embedding model |
| Sentence Transformers | Generates text embeddings |
| FAISS | Vector indexing and similarity search |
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

Before starting, make sure you have:

- Python 3.10 or newer.
- pip installed.
- A Groq API key.
- An internet connection for Groq API requests and the initial embedding model download.
- A PDF document containing extractable text.

## ⚙️ Installation and Setup

Follow these steps to run the project on your computer.

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

Navigate into the project directory:

```bash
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

Update pip:

```bash
pip install -U pip
```

Install the required packages:

```bash
pip install langchain langchain-groq langchain-huggingface langchain-community faiss-cpu sentence-transformers pypdf python-dotenv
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

For example, if your PDF is named `research_paper.pdf`:

```text
pdf-rag-chatbot/
│
├── rag_chatbot.py
├── research_paper.pdf
├── .env
└── README.md
```

Open `rag_chatbot.py` and locate:

```python
PDF_PATH = "kartik.pdf"
```

Replace it with your own PDF filename:

```python
PDF_PATH = "research_paper.pdf"
```

You can use any PDF filename, provided the file exists at the specified path and contains extractable text.

You can also provide an absolute path:

```python
PDF_PATH = "/home/username/Documents/research_paper.pdf"
```

### 6. Run the Application

```bash
python3 rag_chatbot.py
```

The application will:

1. Extract text from your selected PDF.
2. Split the text into chunks.
3. Generate embeddings.
4. Create a FAISS vector store.
5. Start accepting questions.

## 💬 Example Usage

Suppose you provide a PDF containing information about a research paper.

```text
Total chunks: 5
Documents stored: 5

Enter your question (or type exit): What is the main objective of this paper?

Answer:

Source: PDF

[Answer generated using the retrieved PDF context]

Enter your question (or type exit): What is machine learning?

Answer:

Source: General AI knowledge (Groq)

[Answer generated using general model knowledge]

Enter your question (or type exit): exit

Goodbye!
```

*The output above is illustrative. Actual results depend on the supplied PDF and model response.*

## 📁 Project Structure

```text
pdf-rag-chatbot/
│
├── rag_chatbot.py       # Main Python application
├── requirements.txt     # Python dependencies (if included)
├── README.md            # Project documentation
├── .gitignore           # Files excluded from Git
└── .env                 # Groq API key (not uploaded)
```

The PDF is supplied by the user and does not need to be included in the GitHub repository.

## 🔍 Understanding the Core Concepts

### 1. Retrieval-Augmented Generation (RAG)

RAG combines information retrieval with large language models.

Instead of relying entirely on the model's training knowledge, the application first retrieves information from an external document and provides it to the model as context.

### 2. Embeddings

Embeddings are numerical representations of text.

They help the application identify similarities in meaning between a user's question and the document chunks.

### 3. FAISS

FAISS is a library developed by Meta for efficient similarity search over vectors.

It allows the application to retrieve document chunks whose embeddings are closest to the question embedding.

### 4. LangChain

LangChain provides components for building applications with language models.

This project uses LangChain to connect the embedding model, FAISS vector store, and Groq LLM.

### 5. Groq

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

This is an initial implementation developed for learning and experimentation.

- Supports one PDF document per run.
- Extracts text from PDFs; scanned documents may require OCR.
- Uses fixed-size word-based chunking.
- FAISS retrieves the nearest chunks even when they are unrelated.
- Groq's relevance classification can make mistakes.
- The FAISS vector store is rebuilt every time the application runs.
- General AI answers are not automatically verified against external sources.
- The current application uses a fixed PDF filename configured in the Python script.

## 🚧 Future Improvements

- [ ] Allow users to enter a PDF filename at runtime.
- [ ] Support multiple PDF documents.
- [ ] Save and reload FAISS vector stores.
- [ ] Add conversational memory for follow-up questions.
- [ ] Implement improved text chunking.
- [ ] Add reranking for better retrieval accuracy.
- [ ] Improve relevance evaluation.
- [ ] Add OCR support for scanned PDFs.
- [ ] Build a web-based user interface.
- [ ] Display source page numbers and document references.
- [ ] Support additional document formats.

## 🎯 Project Objective

The objective of this project is to understand and implement the fundamentals of Retrieval-Augmented Generation using Python, LangChain, vector embeddings, FAISS, and Groq.

It demonstrates how document processing, semantic search, vector databases, and large language models can work together to create an AI-powered document question-answering system.

---

**Built with Python, LangChain, FAISS, Hugging Face and Groq.**
