# 📚 DocuCite — AI-Powered Document Q&A with Citations

<p align="center">
  <strong>Upload your documents. Ask questions. Get clear answers grounded in your files.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/LLM-Google%20Gemini-4285F4?logo=googlegemini&logoColor=white" alt="Google Gemini">
  <img src="https://img.shields.io/badge/Vector%20Database-ChromaDB-orange" alt="ChromaDB">
  <img src="https://img.shields.io/badge/Architecture-RAG-6A5ACD" alt="RAG">
</p>

**DocuCite** is an AI-powered document question-answering application built using Streamlit, Google Gemini, LangChain and ChromaDB.

It allows users to upload PDF, TXT and DOCX documents, process their content, and ask questions using natural language.

Instead of relying only on an LLM's general knowledge, DocuCite uses **Retrieval-Augmented Generation (RAG)** to retrieve relevant information from uploaded documents and generate context-aware answers with source references, including filenames and PDF page numbers.

---

## ✨ Features

- **Multiple Document Formats** — Upload PDF, TXT and DOCX files.
- **Text Extraction** — Extract document content while retaining PDF page information.
- **Intelligent Chunking** — Split lengthy documents into smaller, overlapping text segments.
- **Gemini Embeddings** — Convert document chunks and user queries into vector embeddings.
- **Persistent Vector Storage** — Store document chunks, embeddings and metadata using ChromaDB.
- **Semantic Search** — Find relevant information based on meaning rather than exact keyword matching.
- **Document-Grounded Q&A** — Generate answers using Gemini with retrieved document context.
- **Source Citations** — Display source filenames and PDF page references.
- **Document Management** — View indexed documents and delete individual documents from the vector database.
- **Storage Management** — Clear all indexed records when needed.
- **Developer Diagnostics** — Test Gemini connectivity and perform semantic searches through the interface.

---

## 🖥️ Application Workflow

DocuCite follows a Retrieval-Augmented Generation (RAG) workflow consisting of two main stages: document indexing and question answering.

### RAG Architecture

```mermaid
flowchart TD
    A[Upload PDF / TXT / DOCX] --> B[Extract Document Text]
    B --> C[Split Text into Chunks]
    C --> D[Generate Gemini Embeddings]
    D --> E[(ChromaDB Vector Store)]

    F[User Question] --> G[Generate Query Embedding]
    G --> H[Semantic Search]
    E --> H
    H --> I[Retrieve Relevant Chunks]
    I --> J[Build Prompt with Context]
    J --> K[Gemini LLM]
    K --> L[Answer with Source References]
```

### How RAG Works in DocuCite

| Step | Process | Description |
|---|---|---|
| 1 | Load | Extract text from uploaded documents. |
| 2 | Split | Divide documents into smaller chunks using RecursiveCharacterTextSplitter. |
| 3 | Embed | Generate vector embeddings using Google's Gemini embedding model. |
| 4 | Store | Save chunks, embeddings and metadata in ChromaDB. |
| 5 | Retrieve | Convert the user query into an embedding and retrieve relevant chunks. |
| 6 | Generate | Pass retrieved context and source information to Gemini. |
| 7 | Respond | Display the generated answer along with its source references. |

---

## 🧰 Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Main programming language |
| Streamlit | Interactive web interface |
| Google Gemini API | LLM responses and text embeddings |
| LangChain | Gemini integrations and text splitting |
| ChromaDB | Persistent vector database |
| PyMuPDF | PDF text extraction and page tracking |
| python-docx | DOCX text extraction |
| python-dotenv | Environment variable management |

---

## 📁 Project Structure

```text
DocuCite/
│
├── app.py                          # Main Streamlit application
│
├── config/                         # Application configuration
│   ├── __init__.py
│   ├── settings.py                 # Environment variables and app settings
│   └── llm.py                      # Gemini LLM initialization
│
├── document_processing/            # Document loading and processing
│   ├── __init__.py
│   ├── loaders.py                  # PDF, TXT and DOCX text extraction
│   └── chunker.py                  # Text splitting and chunk generation
│
├── rag/                            # Retrieval-Augmented Generation pipeline
│   ├── __init__.py
│   ├── embeddings.py               # Gemini embedding generation
│   ├── vector_store.py             # ChromaDB storage and management
│   ├── retriever.py                # Semantic search and retrieval
│   └── pipeline.py                 # End-to-end RAG workflow
│
├── prompts/                        # LLM prompt templates
│   ├── __init__.py
│   └── qa_prompt.py                # Instructions for grounded AI answers
│
├── utils/                          # Utility functions
│   └── validators.py               # Input and validation helpers
│
├── data/                           # Local application data
│   └── uploads/                    # Uploaded documents (if enabled)
│
├── chroma_db/                      # Persistent ChromaDB storage (generated)
│
├── tests/                          # Automated tests
│
├── .env                            # Local secrets and configuration
├── .env.example                    # Example environment variables
├── .gitignore                      # Files excluded from version control
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```

### Project Structure Notes

- **config/** — Manages application settings and Gemini model initialization.
- **document_processing/** — Handles document loading, text extraction and chunking.
- **rag/** — Contains embedding generation, vector storage, retrieval and the RAG pipeline.
- **prompts/** — Stores prompts used to generate grounded AI responses.
- **utils/** — Contains reusable validation and helper functions.
- **chroma_db/** — Generated locally to persist indexed documents and embeddings.
- **tests/** — Contains automated tests for application components.

> **Note:** `.env` and `chroma_db/` contain local configuration and application data. They should not be committed to GitHub. Optional directories and files should be included in the structure only if they exist in your actual repository.

---

## ⚙️ Getting Started

Follow these steps to set up and run DocuCite locally.

### 1. Clone the Repository

```bash
git clone https://github.com/raazydv001/DocuCite.git

cd DocuCite
```

### 2. Create a Virtual Environment

**Windows PowerShell:**

```bash
py -3.12 -m venv .venv

.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt instead:

```bash
.venv\Scripts\activate.bat
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Configure Google Gemini API

Create your Gemini API key through [Google AI Studio](https://aistudio.google.com/).

### 5. Set Up Environment Variables

Create a `.env` file in the root directory.

You can copy `.env.example` and add your own configuration:

```env
GEMINI_API_KEY=your_gemini_api_key

LLM_MODEL=gemini-3.5-flash-lite

EMBEDDING_MODEL=models/gemini-embedding-001

GEMINI_API_BASE_URL=https://generativelanguage.googleapis.com

CHROMA_DB_PATH=./chroma_db
COLLECTION_NAME=docucite
```

**Important:**
- Replace `your_gemini_api_key` with your actual API key.
- Never commit your `.env` file or expose your API key.
- The native LangChain Gemini integration manages its API endpoint. `GEMINI_API_BASE_URL` is retained as an informational configuration value and is not passed as a custom endpoint to the Gemini client.
- Model availability and free-tier quotas may vary depending on your Google AI Studio project and account.

### 6. Run the Application

```bash
streamlit run app.py
```

Streamlit will provide a local URL in your terminal:

```text
http://localhost:8501
```

Open the URL in your browser to access DocuCite.

---

## 🚀 How to Use DocuCite

### Step 1 — Upload Documents

Open the Knowledge Base panel and upload one or more PDF, TXT or DOCX files.

### Step 2 — Process and Index

Start the document processing action.

DocuCite extracts the text, splits it into chunks, generates embeddings and stores the processed information in ChromaDB.

### Step 3 — Ask Questions

Use the chat panel to ask questions about your indexed documents.

The application retrieves relevant document chunks and passes them to Gemini as context.

### Step 4 — Review Answers and Sources

Read the generated Markdown response and review the associated source references.

You can also expand retrieved chunks to inspect the information used by the RAG pipeline.

### Step 5 — Manage Your Knowledge Base

Use the indexed-document list to delete individual documents or clear all indexed records through the storage settings.

> Deleting an indexed document removes its records from ChromaDB. It does not delete the original file stored on your computer.

---

## 🧪 Testing

Run the automated test suite from the project root:

```bash
python -m unittest discover -s tests -v
```

The test suite checks application components such as:

- Document chunking
- Empty-storage handling
- RAG pipeline behaviour

Tests using mocks validate application logic without making live Gemini API calls.

### Suggested Manual Testing

- Upload one PDF, one TXT and one DOCX document.
- Ask a question whose answer exists in an uploaded document.
- Ask a question that is not covered by the uploaded content.
- Verify that displayed filenames and page references are correct.
- Restart Streamlit and check whether ChromaDB records persist.
- Delete one indexed document and verify that other documents remain searchable.
- Clear the database and verify that its record count becomes zero.

---

## 🔒 Privacy and Data Notes

- Keep your Gemini API key in `.env` and exclude it from version control.
- ChromaDB stores indexed data locally in the configured `CHROMA_DB_PATH` directory.
- Uploaded document content is sent to the configured Gemini API for embedding generation and answer generation.
- Avoid uploading confidential or sensitive documents unless you are authorized to process them using that service.
- Deleting records from ChromaDB does not remove original files from your computer.
- The application uses Streamlit session state for active chat and in-memory processing previews. Chat history is not maintained as a permanent conversation archive.

---

## ⚠️ Current Limitations

- **Scanned PDFs:** Text extraction relies on existing document text layers. Image-only and scanned PDFs may require OCR, which is not currently included.
- **Citation Verification:** Source references are generated from retrieved chunk metadata. Always verify the cited document and page for important information.
- **Retrieval Scope:** The current system retrieves a limited number of relevant chunks. Large or complex documents may require tuning chunk size, overlap and retrieval count.
- **Local Storage:** ChromaDB uses local persistent storage. The current application is intended for single-user local use rather than multi-user hosting.
- **API Limits:** Gemini model availability and request quotas depend on the API key, project and Google AI Studio limits.

---

## 🛣️ Future Improvements

Potential improvements planned for future versions:

- [ ] OCR support for scanned PDF documents.
- [ ] Similarity threshold and retrieval-quality tuning.
- [ ] More precise and verifiable inline citations.
- [ ] Document preview and page navigation.
- [ ] Persistent chat history and multiple knowledge-base collections.
- [ ] Improved automated integration tests.
- [ ] Deployment configuration for hosted environments.

---

## 🤝 Contributing

Suggestions, bug reports and improvements are welcome!

To contribute:

1. Fork the repository.
2. Create a new feature branch.
3. Make your changes.
4. Test your changes locally.
5. Submit a pull request with a clear description.

---

## 📄 License

No license has been specified for this repository yet.

A `LICENSE` file should be added before presenting the project as open source or granting reuse permissions.

---

<p align="center">
  <strong>DocuCite</strong><br>
  <em>Turn your documents into a searchable knowledge base.</em>
</p>
