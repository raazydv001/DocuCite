📚 DocuCite — AI-Powered Document Q&A with Citations
<p align="center">
  <strong>Upload your documents. Ask questions. Get clear answers grounded in your files.</strong>
</p><p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/LLM-Google%20Gemini-4285F4?logo=googlegemini&logoColor=white" alt="Google Gemini">
  <img src="https://img.shields.io/badge/Vector%20Database-ChromaDB-orange" alt="ChromaDB">
  <img src="https://img.shields.io/badge/Architecture-RAG-6A5ACD" alt="RAG">
</p>DocuCite is a document question-answering application built with Streamlit, Google Gemini, LangChain and ChromaDB. It lets users upload PDF, TXT and DOCX files, converts their content into searchable chunks, and answers questions using the information retrieved from those documents.

Instead of relying only on a language model's general knowledge, DocuCite uses a Retrieval-Augmented Generation (RAG) workflow to provide document-grounded responses with source references such as filenames and PDF page numbers.
✨ Features
- Multiple document formats — Upload PDF, TXT and DOCX files.
- Text extraction — Extract text from supported documents, retaining PDF page information.
- Intelligent chunking — Split long documents into smaller, overlapping text segments.
- Gemini embeddings — Convert document chunks and user questions into vector representations.
- Persistent vector storage — Store document chunks, embeddings and metadata in ChromaDB.
- Semantic search — Retrieve relevant content based on meaning, not only exact keyword matches.
- Document-grounded Q&A — Ask questions and generate structured Markdown answers with Gemini using retrieved context.
- Source references — Display source filenames and page numbers associated with retrieved content.
- Document management — View indexed documents and delete an individual document from the vector database.
- Storage controls — Clear all indexed records when needed.
- Developer diagnostics — Test the Gemini connection and run semantic searches from the interface.
🖥️ Application Workflow
```mermaid
flowchart TD
    A[Upload PDF / TXT / DOCX] --> B[Extract document text]
    B --> C[Split text into chunks]
    C --> D[Generate Gemini embeddings]
    D --> E[Store chunks, vectors and metadata in ChromaDB]

    F[User asks a question] --> G[Generate query embedding]
    G --> H[Semantic search in ChromaDB]
    E --> H
    H --> I[Retrieve relevant chunks]
    I --> J[Build prompt with context and source labels]
    J --> K[Gemini generates an answer]
    K --> L[Display answer and source references]
```
How RAG works in DocuCite
1. Load: The application extracts text from the uploaded files.
2. Split: RecursiveCharacterTextSplitter divides the text into manageable chunks while retaining source metadata.
3. Embed: Gemini creates vector embeddings for each chunk.
4. Store: ChromaDB stores the chunk text, vectors and metadata persistently on the local machine.
5. Retrieve: When a user asks a question, DocuCite embeds the query and retrieves the most relevant chunks.
6. Generate: The retrieved text and source labels are added to a prompt and sent to Gemini.
7. Respond: The application displays Gemini's answer in Markdown and shows the associated source references.
🧰 Tech Stack
Technology	Purpose
Python 3.12	Main programming language
Streamlit	Interactive web interface
Google Gemini API	Chat completion and text embeddings
LangChain	Gemini integrations and text splitting
ChromaDB	Persistent vector database
PyMuPDF	PDF text extraction, page by page
python-docx	DOCX text extraction
python-dotenv	Load environment variables from .env

## 📁 Project Structure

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
│   └── qa_prompt.py                # Instructions for grounded answers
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
├── .env                            # API keys and local configuration
├── .env.example                    # Example environment variables
├── .gitignore                      # Files and folders excluded from Git
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation


### Important Notes

- **`.env`** — Stores your API keys and secrets. Never commit this file to GitHub.
- **`.env.example`** — Provides a template for the required environment variables.
- **`chroma_db/`** — Generated locally when documents are indexed. Its database files should not be committed to GitHub.
- **`data/uploads/`** — Used as a local upload directory when file storage is enabled.

⚙️ Getting Started
Follow these steps to run DocuCite locally.
1. Clone the repository
git clone https://github.com/raazydv001/DocuCite.git
cd DocuCite
2. Create a virtual environment
Windows PowerShell:
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
If PowerShell blocks activation, you can use Command Prompt instead:
.venv\Scripts\activate.bat
3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
4. Create a Gemini API key
Create an API key in Google AI Studio.
5. Configure environment variables
Create a .env file in the project root. You can copy .env.example and add your own API key.
GEMINI_API_KEY=your_gemini_api_key

LLM_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=models/gemini-embedding-001

GEMINI_API_BASE_URL=https://generativelanguage.googleapis.com

CHROMA_DB_PATH=./chroma_db
COLLECTION_NAME=docucite
Important: Replace your_gemini_api_key with your own key. Never commit .env or share your API key. The native LangChain Gemini integration manages its API endpoint; GEMINI_API_BASE_URL is retained as an informational configuration value and is not passed as a custom endpoint to the Gemini client.

Model availability and free-tier quotas can vary by Google AI Studio project and account. Check your available models and usage in AI Studio if a model or quota error occurs.
6. Run the application
streamlit run app.py
Streamlit will display a local URL in the terminal, usually:
http://localhost:8501
Open that address in your browser.
🚀 How to Use DocuCite
Step 1 — Upload documents
Open the Knowledge Base panel and upload one or more PDF, TXT or DOCX files.
Step 2 — Process and index
Choose the processing action. DocuCite extracts the text, splits it into chunks, generates Gemini embeddings and stores the chunks in ChromaDB.
Step 3 — Ask questions
Use the chat panel to ask questions about the indexed documents. DocuCite retrieves relevant chunks and passes them to Gemini as context.
Step 4 — Review the answer and sources
Read the structured Markdown response and check the source references. You can also expand the retrieved chunks to inspect the text used by the RAG pipeline.
Step 5 — Manage your knowledge base
The indexed-document list allows you to delete an individual document's indexed chunks. Storage settings also provide an option to clear all indexed records.
Deleting an indexed document removes its records from ChromaDB. It does not delete the original file on your computer.

🧪 Testing
Run the automated tests from the project root:
python -m unittest discover -s tests -v
The test suite can be used to check document chunking, empty-storage handling and RAG pipeline behaviour. Tests that use mocks validate application logic without making live Gemini API calls. Also test the full application manually with your own API key and sample documents.
Suggested manual checks
- Upload one PDF, one TXT and one DOCX file.
- Ask a question whose answer is present in an indexed document.
- Ask a question that is not covered by the uploaded content.
- Check that the displayed filename and page references point to the relevant source.
- Restart Streamlit and verify that ChromaDB records persist.
- Delete one indexed document and confirm that the other indexed documents remain searchable.
- Clear the database and confirm that its record count becomes zero.
🔒 Privacy and Data Notes
- Keep your Gemini API key in .env and exclude it from version control.
- ChromaDB data is stored locally in the configured CHROMA_DB_PATH directory.
- Uploaded content is sent to the configured Gemini API for embedding and answer generation. Do not upload confidential or sensitive documents unless you are permitted to process them with that service.
- Deleting records from ChromaDB does not remove original files from your computer.
- The current application uses Streamlit session state for the active chat and in-memory processing previews; chat history is not a permanent conversation archive.
⚠️ Current Limitations
- Scanned PDFs: Text extraction is based on document text layers. Image-only or scanned PDFs may require OCR, which is not currently included.
- Citation verification: Source labels are derived from retrieved chunk metadata. Always check the cited document and page for important or high-stakes information.
- Retrieval scope: The current question-answering flow retrieves a limited number of relevant chunks. Very large or complex documents may need tuning of chunk size, overlap and retrieval count.
- Local storage: The current setup uses a local ChromaDB directory and is intended as a single-user local application, not a multi-user hosted service.
- API limits: Gemini model access and request quotas depend on the API key, project and current Google AI Studio limits.
🛣️ Possible Future Improvements
- OCR support for scanned PDFs.
- Similarity threshold and retrieval-quality tuning.
- More precise, verifiable inline citations.
- Document preview and page navigation.
- Persistent chat history and multiple knowledge-base collections.
- Improved automated integration tests and deployment configuration.
🤝 Contributing
Suggestions, bug reports and improvements are welcome. For a change, create a branch, make the update, test it locally and open a pull request with a clear description of the change.
📄 License
No license has been specified for this repository yet. Add a LICENSE file before presenting the project as open source or granting reuse permissions.
<p align="center">
  <strong>DocuCite</strong><br>
  <em>Turn your documents into a searchable knowledge base.</em>
</p>
