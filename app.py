
import streamlit as st

from config.llm import get_llm
from document_processing.loaders import extract_document
from document_processing.chunker import split_documents

from rag.vector_store import store_chunks, get_collection_count
from rag.retriever import retrieve_documents

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="DocuCite",
    page_icon="📚",
    layout="wide"
)


# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("📚 DocuCite")

st.subheader("Document Q&A with Citations")

st.write(
    "Upload your documents and prepare them "
    "for AI-powered question answering."
)

st.divider()


# --------------------------------------------------
# Initialize Session State
# --------------------------------------------------

if "extracted_documents" not in st.session_state:
    st.session_state["extracted_documents"] = []

if "document_chunks" not in st.session_state:
    st.session_state["document_chunks"] = []


# --------------------------------------------------
# Document Upload Section
# --------------------------------------------------

st.header("📄 Upload Documents")

uploaded_files = st.file_uploader(
    "Choose your documents",
    type=["pdf", "txt", "docx"],
    accept_multiple_files=True,
    help="Supported formats: PDF, TXT and DOCX"
)


if uploaded_files:

    st.write(f"Uploaded files: {len(uploaded_files)}")

    if st.button("Extract Document Text", type="primary"):

        all_documents = []

        progress_bar = st.progress(0)
        status_text = st.empty()

        for index, uploaded_file in enumerate(uploaded_files):

            status_text.write(
                f"Processing: {uploaded_file.name}"
            )

            try:
                extracted_data = extract_document(
                    uploaded_file
                )

                all_documents.extend(extracted_data)

                st.success(
                    f"Successfully extracted: {uploaded_file.name}"
                )

            except Exception as e:
                st.error(
                    f"Error processing {uploaded_file.name}: {e}"
                )

            progress_bar.progress(
                (index + 1) / len(uploaded_files)
            )

        status_text.empty()

        if all_documents:

            st.session_state["extracted_documents"] = all_documents

            # Clear old chunks when new documents are extracted.
            st.session_state["document_chunks"] = []

            st.success(
                f"Extraction completed! "
                f"{len(all_documents)} text records extracted."
            )

        else:
            st.session_state["extracted_documents"] = []
            st.session_state["document_chunks"] = []

            st.warning(
                "No readable document content was extracted."
            )


# --------------------------------------------------
# Display Extracted Text
# --------------------------------------------------

if st.session_state["extracted_documents"]:

    st.divider()

    st.header("📖 Extracted Document Content")

    documents = st.session_state["extracted_documents"]

    for index, document in enumerate(documents):

        source = document["source"]
        page = document["page"]

        if page is not None:
            heading = f"{source} - Page {page}"
        else:
            heading = source

        with st.expander(heading):

            st.write(document["text"])

            st.caption(
                f"Characters extracted: {len(document['text'])}"
            )


# --------------------------------------------------
# Stage 3: Text Chunking
# --------------------------------------------------

st.divider()

st.header("✂️ Step 3: Text Chunking")

st.write(
    "Split extracted document text into smaller chunks "
    "for better semantic search and retrieval."
)

if st.button("Split Extracted Documents into Chunks"):

    if not st.session_state["extracted_documents"]:

        st.warning("Please extract documents first.")

    else:

        try:

            chunks = split_documents(
                st.session_state["extracted_documents"]
            )

            st.session_state["document_chunks"] = chunks

            st.success(
                f"Successfully created {len(chunks)} text chunks."
            )

        except Exception as e:

            st.error("Unable to split documents into chunks.")
            st.exception(e)


# --------------------------------------------------
# Display Chunk Preview
# --------------------------------------------------

if st.session_state["document_chunks"]:

    st.subheader("🔍 Chunk Preview")

    chunks = st.session_state["document_chunks"]

    st.metric(
        label="Total Chunks Created",
        value=len(chunks)
    )

    for index, chunk in enumerate(chunks):

        with st.expander(f"Chunk {index + 1}"):

            st.write(
                "**Source:**",
                chunk["metadata"]["source"]
            )

            st.write(
                "**Page:**",
                chunk["metadata"]["page"]
            )

            st.write(
                "**Chunk ID:**",
                chunk["metadata"]["chunk_id"]
            )

            st.write(
                "**Characters:**",
                len(chunk["text"])
            )

            st.divider()

            st.write(chunk["text"])


# --------------------------------------------------
# Stage 4: Store Chunks in ChromaDB
# --------------------------------------------------

st.divider()

st.header("🗄️ Step 4: Store Embeddings in ChromaDB")

if st.button("Generate Embeddings and Store in ChromaDB"):

    if not st.session_state["document_chunks"]:

        st.warning("Please generate document chunks first.")

    else:

        try:

            with st.spinner(
                "Generating Gemini embeddings and storing in ChromaDB..."
            ):

                total_stored = store_chunks(
                    st.session_state["document_chunks"]
                )

            st.success(
                f"Successfully stored {total_stored} chunks in ChromaDB!"
            )

        except Exception as e:

            st.error("Unable to store chunks in ChromaDB.")
            st.exception(e)


# --------------------------------------------------
# Display ChromaDB Information
# --------------------------------------------------

try:

    total_records = get_collection_count()

    st.metric(
        label="Total Records in ChromaDB",
        value=total_records
    )

except Exception as e:

    st.warning(f"Unable to access ChromaDB: {e}")


# --------------------------------------------------
# Stage 4: Semantic Search
# --------------------------------------------------

st.divider()

st.header("🔎 Step 4: Test Semantic Search")

st.write(
    "Enter a question to find relevant information "
    "from your stored documents."
)

search_question = st.text_input(
    "Enter your search question",
    placeholder="Explain object-oriented programming in Java"
)

if st.button("Search Documents"):

    if not search_question.strip():

        st.warning("Please enter a search question.")

    else:

        try:

            with st.spinner("Searching relevant document chunks..."):

                results = retrieve_documents(
                    question=search_question,
                    top_k=3
                )

            if results:

                st.success(
                    f"Found {len(results)} relevant chunks."
                )

                for index, result in enumerate(results):

                    metadata = result["metadata"]

                    with st.expander(
                        f"Result {index + 1}"
                    ):

                        st.write(
                            "**Source:**",
                            metadata.get("source", "Unknown")
                        )

                        st.write(
                            "**Page:**",
                            metadata.get("page", "Not available")
                        )

                        st.write(
                            "**Chunk ID:**",
                            metadata.get("chunk_id", "Unknown")
                        )

                        st.write(
                            "**Cosine Distance:**",
                            round(result["distance"], 4)
                        )

                        st.divider()

                        st.write(result["text"])

            else:

                st.warning(
                    "No documents found. Please store document chunks first."
                )

        except Exception as e:

            st.error("Semantic search failed.")
            st.exception(e)


# --------------------------------------------------
# Gemini Connection Test
# --------------------------------------------------

st.divider()

st.header("🤖 Gemini Connection Test")

user_question = st.text_area(
    "Enter your question",
    placeholder="What is Artificial Intelligence?",
    height=100
)


if st.button("Test Gemini Connection"):

    if not user_question.strip():

        st.warning("Please enter a question first.")

    else:

        try:

            with st.spinner("Connecting to Gemini..."):

                llm = get_llm()

                response = llm.invoke(user_question)

            st.success("Gemini connection successful!")

            st.subheader("Gemini Response")

            st.write(response.content)

        except Exception as e:

            st.error("Unable to generate a response.")

            st.exception(e)
