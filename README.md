# PDF-Based RAG Chatbot with LangChain, FAISS & Groq

A beginner-friendly **Retrieval-Augmented Generation (RAG)** project that allows users to ask questions about a PDF document.

The application retrieves relevant information from the uploaded PDF using semantic search and generates answers using Groq's LLM. If the document does not contain enough information to answer a question, it falls back to the model's general knowledge.

## 🚀 Features

- **PDF Text Extraction:** Extracts readable text from PDF documents using PyPDF.
- **Text Chunking:** Splits extracted text into smaller chunks with overlapping content.
- **Text Embeddings:** Converts text chunks into numerical vectors using Sentence Transformers.
- **Vector Database:** Uses FAISS for efficient similarity search.
- **Semantic Search:** Retrieves document chunks based on the meaning of a question.
- **RAG Pipeline:** Provides retrieved document context to the LLM before generating an answer.
- **General Knowledge Fallback:** Uses Groq's LLM when the PDF does not contain sufficient information.
- **Streaming Responses:** Displays generated answers incrementally.
- **Local Embeddings:** Generates embeddings locally using the CPU.

## 🧠 How Does It Work?

### Document Processing

1. Load a PDF document.
2. Extract its text.
3. Divide the text into smaller chunks.
4. Convert each chunk into a numerical embedding.
5. Store the embeddings in a FAISS vector store.

### Question Answering

1. The user enters a question.
2. The embedding model represents the question as a vector.
3. FAISS searches for the most similar document chunks.
4. Groq evaluates whether the retrieved context contains enough information to answer the question.
5. If relevant information exists, Groq generates an answer using the PDF context.
6. Otherwise, Groq uses its general knowledge to answer the question.

### Architecture

```text
             PDF DOCUMENT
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
USER QUESTION ----+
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
  Relevant Context      Irrelevant Context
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
| FAISS | Vector storage and similarity search |
| PyPDF | Extracts text from PDF documents |
| python-dotenv | Loads environment variables |

### Models Used

**LLM**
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
- Internet connection for API requests and initial model download.
- A PDF document containing extractable text.

## ⚙️ Installation and Setup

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

```bash
pip install -U pip
```

Install the required packages:

```bash
pip install langchain langchain-groq langchain-huggingface langchain-community faiss-cpu sentence-transformers pypdf python-dotenv
```

### 4. Configure the Groq API Key

Create a file named `.env` in the project directory.

Add:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get your API key from:

https://console.groq.com/keys

**Important:** Never upload your `.env` file or expose your API key on GitHub.

### 5. Add Your PDF Document

Place your PDF document in the project directory.

Example:

```text
your-project/
│
├── rag_chatbot.py
├── kartik.pdf
├── .env
└── hello/
```

The current Python code uses:

```python
PDF_PATH = "kartik.pdf"
```

Change this variable if your PDF has a different name.

### 6. Run the Project

```bash
python3 rag_chatbot.py
```

The application will extract the PDF text, generate embeddings, create the FAISS vector store, and start accepting questions.

## 💬 Example Usage

```text
Total chunks: 5
Documents stored: 5

Enter your question (or type exit): What is Kartik's profile?

Answer:

Source: PDF

[Answer generated using the retrieved PDF context]

Enter your question (or type exit): What is FIFA?

Answer:

Source: General AI knowledge (Groq)

[Answer generated using general model knowledge]

Enter your question (or type exit): exit

Goodbye!
```

*The output above is illustrative. Actual answers depend on the PDF content and model response.*

## 📁 Project Structure

```text
pdf-rag-chatbot/
│
├── rag_chatbot.py       # Main application
├── kartik.pdf           # Input PDF document (local)
├── .env                 # Groq API key (not uploaded)
├── .gitignore           # Files excluded from Git
└── README.md            # Project documentation
```

## 🔍 Understanding Important Concepts

### 1. What is RAG?

Retrieval-Augmented Generation is a technique that combines information retrieval with large language models.

Instead of asking an LLM to answer everything from its training knowledge, RAG first retrieves relevant information from an external data source and provides it as context.

### 2. What are Embeddings?

Embeddings are numerical representations of text.

They allow the application to compare the semantic meaning of questions and document chunks.

### 3. What is FAISS?

FAISS is a library developed by Meta for efficient similarity search over vectors.

In this project, it helps retrieve document chunks that are semantically similar to the user's question.

### 4. What is LangChain?

LangChain is a framework that provides components for building applications using language models.

This project uses LangChain to integrate Groq, embeddings, and the FAISS vector store.

### 5. What is Groq?

Groq provides an API for running large language models.

The project uses Groq to evaluate retrieved context and generate the final response.

## 🔐 Security and Privacy

- Keep your Groq API key inside `.env`.
- Never commit `.env` to GitHub.
- Add `.env` to `.gitignore`.
- Avoid uploading confidential or sensitive PDF documents to public repositories.
- Retrieved PDF content is sent to Groq when generating document-based answers. Do not use sensitive documents unless you are permitted to process them through the API.
- General AI responses may contain inaccuracies and should be independently verified when accuracy is important.

## ⚠️ Current Limitations

This is an initial implementation intended for learning and experimentation.

- Only PDF text extraction is implemented.
- Scanned PDFs may require OCR.
- Chunking currently uses a fixed word count.
- FAISS retrieves the nearest chunks even when they are not relevant.
- Groq's relevance classification is not guaranteed to be correct.
- The vector store is currently created again each time the application runs.
- General AI fallback answers are not automatically verified against external sources.
- The application currently supports a single PDF at a time.

## 🚧 Future Improvements

- [ ] Persistent FAISS vector storage.
- [ ] Support for multiple PDF documents.
- [ ] Conversational memory for follow-up questions.
- [ ] Improved chunking using recursive character text splitting.
- [ ] Improved retrieval with reranking.
- [ ] More reliable relevance evaluation.
- [ ] OCR support for scanned PDFs.
- [ ] Web-based user interface.
- [ ] Source citations and page references in answers.
- [ ] Support for additional document formats.

## 🎯 Project Objective

The objective of this project is to understand and implement the fundamental concepts of Retrieval-Augmented Generation using Python and LangChain.

It demonstrates how document processing, embeddings, vector databases, semantic search, and LLMs can work together to build a practical AI-powered document question-answering system.

---

**Built with Python, LangChain, FAISS, Hugging Face and Groq.**
