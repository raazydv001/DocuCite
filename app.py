import streamlit as st

from config.llm import get_llm
from document_processing.loaders import extract_document
from document_processing.chunker import split_documents

from rag.vector_store import (
    store_chunks,
    get_collection,
    get_collection_count,
    clear_collection,
)
from rag.retriever import retrieve_documents
from rag.pipeline import answer_question


# --------------------------------------------------
# Page configuration (must be the first Streamlit call)
# --------------------------------------------------

st.set_page_config(
    page_title="DocuCite | Document Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# --------------------------------------------------
# Styling
# --------------------------------------------------

st.markdown(
    """
    <style>
        .stApp {
            background: #f5f6fa;
        }

        .block-container {
            max-width: 1750px;
            padding-top: 1.25rem;
            padding-bottom: 1.5rem;
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            background: #ffffff;
            border: 1px solid #e7e9ef;
            border-radius: 15px;
        }

        [data-testid="stFileUploaderDropzone"] {
            background: #fbfcff;
            border: 1.5px dashed #cbd2df;
            border-radius: 13px;
        }

        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #64748b;
        }

        .brand-title {
            font-size: 1.35rem;
            font-weight: 750;
            letter-spacing: -0.4px;
            color: #202633;
            margin-bottom: 0;
        }

        .muted-text {
            color: #788191;
            font-size: 0.86rem;
        }

        .section-eyebrow {
            color: #7b8494;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            margin-bottom: 0.3rem;
        }

        .status-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #16a36a;
            margin-right: 6px;
        }

        div.stButton > button {
            border-radius: 10px;
            font-weight: 600;
            min-height: 2.55rem;
        }

        div[data-testid="stChatMessage"] {
            border: 1px solid #edf0f4;
            border-radius: 13px;
            padding: 0.7rem 0.85rem;
            background: #ffffff;
        }

        div[data-testid="stChatInput"] {
            background: #ffffff;
            border-radius: 12px;
        }

        hr {
            border-color: #edf0f4;
        }

        @media (max-width: 900px) {
            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Session state
# --------------------------------------------------

DEFAULT_STATE = {
    "extracted_documents": [],
    "document_chunks": [],
    "chat_history": [],
    "qa_result": None,
}

for state_key, default_value in DEFAULT_STATE.items():
    if state_key not in st.session_state:
        st.session_state[state_key] = default_value


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def format_file_size(size_in_bytes):
    """Return a readable file size."""
    if size_in_bytes < 1024:
        return f"{size_in_bytes} B"
    if size_in_bytes < 1024 * 1024:
        return f"{size_in_bytes / 1024:.1f} KB"
    return f"{size_in_bytes / (1024 * 1024):.1f} MB"


def get_indexed_sources():
    """Read indexed filenames and chunk counts from persistent ChromaDB."""
    collection = get_collection()
    stored_data = collection.get(include=["metadatas"])

    source_counts = {}

    for metadata in stored_data.get("metadatas", []) or []:
        if not metadata:
            continue

        source_name = metadata.get("source")
        if source_name:
            source_counts[source_name] = source_counts.get(source_name, 0) + 1

    return source_counts


def render_sources(sources):
    """Display source names and page numbers returned by the RAG pipeline."""
    if not sources:
        return

    st.caption("Sources used")
    for source in sources:
        source_name = source.get("source", "Unknown")
        page_number = source.get("page")

        if page_number is not None:
            st.markdown(f"📄 **{source_name}** · Page {page_number}")
        else:
            st.markdown(f"📄 **{source_name}**")


def render_chat_message(message):
    """Render a saved chat message, including citations and retrieved chunks."""
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            render_sources(message["sources"])

        retrieved = message.get("retrieved_documents") or []
        if retrieved:
            with st.expander("View retrieved document chunks"):
                for index, document in enumerate(retrieved, start=1):
                    metadata = document.get("metadata", {})
                    source_name = metadata.get("source", "Unknown")
                    page_number = metadata.get("page")

                    heading = f"Chunk {index} · {source_name}"
                    if page_number is not None:
                        heading += f" · Page {page_number}"

                    st.markdown(f"**{heading}**")
                    st.write(document.get("text", ""))
                    if document.get("distance") is not None:
                        st.caption(
                            f"Cosine distance: {document['distance']:.4f}"
                        )


# --------------------------------------------------
# Load database status
# --------------------------------------------------

try:
    total_records = get_collection_count()
    indexed_sources = get_indexed_sources()
    database_error = None
except Exception as error:
    total_records = 0
    indexed_sources = {}
    database_error = str(error)


# --------------------------------------------------
# Three-panel workspace
# --------------------------------------------------

nav_col, knowledge_col, assistant_col = st.columns(
    [0.19, 0.38, 0.43],
    gap="medium",
)


# ==================================================
# LEFT PANEL: Workspace navigation and settings
# ==================================================

with nav_col:
    with st.container(border=True):
        st.markdown(
            "<p class='brand-title'>📚 DocuCite</p>"
            "<p class='muted-text'>Document intelligence workspace</p>",
            unsafe_allow_html=True,
        )

        st.divider()

        st.markdown("<p class='section-eyebrow'>Workspace</p>", unsafe_allow_html=True)
        st.markdown("**⌂　Home**")
        st.caption("Your personal knowledge base")

        st.divider()

        st.markdown("<p class='section-eyebrow'>Knowledge base</p>", unsafe_allow_html=True)
        st.metric("Indexed chunks", total_records)
        st.metric("Indexed documents", len(indexed_sources))

        if database_error:
            st.error(f"Database unavailable: {database_error}")
        elif total_records > 0:
            st.markdown(
                "<span class='status-dot'></span><span>Vector database ready</span>",
                unsafe_allow_html=True,
            )
        else:
            st.caption("No documents indexed yet")

        st.divider()

        with st.expander("⚙️ Settings and tools"):
            st.markdown("**Gemini connection test**")
            test_question = st.text_input(
                "Test prompt",
                value="Reply with: Gemini connection successful.",
                key="gemini_test_prompt",
            )

            if st.button("Test Gemini", key="test_gemini_button", use_container_width=True):
                try:
                    with st.spinner("Contacting Gemini..."):
                        llm = get_llm()
                        test_response = llm.invoke(test_question)
                    st.success("Gemini connection successful")
                    st.write(test_response.content)
                except Exception as error:
                    st.error("Gemini connection failed")
                    st.exception(error)

            st.divider()
            st.markdown("**Semantic search diagnostic**")
            diagnostic_question = st.text_input(
                "Search query",
                placeholder="e.g. Explain inheritance in Java",
                key="diagnostic_search_question",
            )

            if st.button("Run semantic search", key="diagnostic_search_button", use_container_width=True):
                if not diagnostic_question.strip():
                    st.warning("Enter a search query first.")
                elif total_records == 0:
                    st.warning("ChromaDB is empty. Index a document first.")
                else:
                    try:
                        with st.spinner("Searching ChromaDB..."):
                            search_results = retrieve_documents(
                                diagnostic_question,
                                top_k=3,
                            )
                        if not search_results:
                            st.info("No matching chunks were returned.")
                        else:
                            for result_index, result in enumerate(search_results, start=1):
                                metadata = result.get("metadata", {})
                                st.markdown(
                                    f"**Result {result_index}: "
                                    f"{metadata.get('source', 'Unknown')}**"
                                )
                                st.caption(
                                    f"Page: {metadata.get('page', 'N/A')} · "
                                    f"Distance: {result.get('distance', 0):.4f}"
                                )
                                st.write(result.get("text", ""))
                    except Exception as error:
                        st.error("Semantic search failed.")
                        st.exception(error)

            st.divider()
            st.markdown("**Storage management**")
            st.caption("This permanently deletes all indexed chunks from ChromaDB.")
            confirm_clear = st.checkbox(
                "I understand; delete all indexed records",
                key="confirm_clear_storage",
            )

            if st.button(
                "Clear all indexed documents",
                disabled=not confirm_clear,
                key="clear_storage_button",
                use_container_width=True,
            ):
                try:
                    deleted_count = clear_collection()
                    st.session_state["chat_history"] = []
                    st.session_state["extracted_documents"] = []
                    st.session_state["document_chunks"] = []
                    st.session_state["qa_result"] = None
                    st.session_state["ui_notice"] = (
                        f"Storage cleared. Deleted {deleted_count} stored chunks."
                    )
                    st.rerun()
                except Exception as error:
                    st.error("Could not clear ChromaDB storage.")
                    st.exception(error)

        st.divider()
        st.caption("Powered by Gemini · ChromaDB · Streamlit")


# ==================================================
# CENTER PANEL: Upload and knowledge base
# ==================================================

with knowledge_col:
    with st.container(border=True):
        st.markdown("<p class='section-eyebrow'>Knowledge workspace</p>", unsafe_allow_html=True)
        st.title("Knowledge Base")
        st.caption("Upload documents and make them searchable by the AI assistant.")

        uploaded_files = st.file_uploader(
            "Add documents to your knowledge base",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
            help="Supported formats: PDF, TXT and DOCX.",
            key="knowledge_file_uploader",
        )

        if uploaded_files:
            st.caption(f"{len(uploaded_files)} file(s) selected")
            for uploaded_file in uploaded_files:
                file_columns = st.columns([0.62, 0.38])
                with file_columns[0]:
                    st.write(f"📄 {uploaded_file.name}")
                with file_columns[1]:
                    st.caption(format_file_size(uploaded_file.size))

        process_disabled = not uploaded_files
        if st.button(
            "＋  Process and index documents",
            type="primary",
            disabled=process_disabled,
            use_container_width=True,
            key="process_and_index_button",
        ):
            all_documents = []
            failed_files = []
            progress_bar = st.progress(0.0)
            status_area = st.empty()

            for file_index, uploaded_file in enumerate(uploaded_files):
                status_area.info(f"Extracting text: {uploaded_file.name}")
                try:
                    extracted_data = extract_document(uploaded_file)
                    all_documents.extend(extracted_data)
                except Exception as error:
                    failed_files.append((uploaded_file.name, str(error)))

                progress_bar.progress((file_index + 1) / len(uploaded_files))

            st.session_state["extracted_documents"] = all_documents
            st.session_state["document_chunks"] = []

            if not all_documents:
                status_area.empty()
                st.warning("No readable text was extracted. Check that the files contain selectable text.")
                for filename, error_message in failed_files:
                    st.error(f"{filename}: {error_message}")
            else:
                try:
                    status_area.info("Splitting document text into chunks...")
                    chunks = split_documents(all_documents)
                    st.session_state["document_chunks"] = chunks

                    if not chunks:
                        raise ValueError("No non-empty text chunks were created.")

                    status_area.info("Generating Gemini embeddings and saving to ChromaDB...")
                    stored_count = store_chunks(chunks)
                    status_area.empty()
                    indexed_file_count = len({
                        document.get("source")
                        for document in all_documents
                        if document.get("source")
                    })
                    st.session_state["ui_notice"] = (
                        f"Indexed successfully: {stored_count} chunks from "
                        f"{indexed_file_count} document(s)."
                    )

                    if failed_files:
                        for filename, error_message in failed_files:
                            st.warning(f"Could not process {filename}: {error_message}")

                    st.rerun()

                except Exception as error:
                    status_area.empty()
                    st.error("Document processing or indexing failed.")
                    st.exception(error)

        st.divider()

        # Refresh the persistent database view after indexing or clearing.
        try:
            total_records = get_collection_count()
            indexed_sources = get_indexed_sources()
        except Exception as error:
            total_records = 0
            indexed_sources = {}
            st.error(f"Could not read the knowledge base: {error}")

        header_columns = st.columns([0.68, 0.32])
        with header_columns[0]:
            st.subheader("Your documents")
        with header_columns[1]:
            st.caption(f"{len(indexed_sources)} indexed · {total_records} chunks")

        if indexed_sources:
            for source_name, chunk_count in sorted(indexed_sources.items()):
                with st.container(border=True):
                    row_columns = st.columns([0.58, 0.22, 0.20])
                    extension = source_name.rsplit(".", 1)[-1].upper() if "." in source_name else "FILE"
                    with row_columns[0]:
                        st.markdown(f"**📄 {source_name}**")
                        st.caption(f"{extension} document")
                    with row_columns[1]:
                        st.markdown(":green[● Indexed]")
                    with row_columns[2]:
                        st.caption(f"{chunk_count} chunks")
        else:
            st.info(
                "Your knowledge base is empty. Upload a PDF, TXT or DOCX file above, "
                "then select **Process and index documents**."
            )

        if st.session_state["extracted_documents"] or st.session_state["document_chunks"]:
            with st.expander("View processing details"):
                st.write(
                    f"Extracted text records: {len(st.session_state['extracted_documents'])}"
                )
                st.write(
                    f"Generated chunks: {len(st.session_state['document_chunks'])}"
                )

                if st.session_state["extracted_documents"]:
                    st.markdown("**Extracted text preview**")
                    first_document = st.session_state["extracted_documents"][0]
                    st.caption(
                        f"{first_document.get('source', 'Unknown')} · "
                        f"Page {first_document.get('page', 'N/A')}"
                    )
                    st.write(first_document.get("text", "")[:2000])

                if st.session_state["document_chunks"]:
                    st.markdown("**First chunk preview**")
                    first_chunk = st.session_state["document_chunks"][0]
                    st.write(first_chunk.get("text", ""))


# ==================================================
# RIGHT PANEL: AI assistant and RAG chat
# ==================================================

with assistant_col:
    with st.container(border=True):
        assistant_header, chat_actions = st.columns([0.72, 0.28])

        with assistant_header:
            st.markdown("### 🤖 AI Assistant")
            if total_records > 0:
                st.markdown(
                    "<span class='status-dot'></span><span class='muted-text'>RAG active · Knowledge base ready</span>",
                    unsafe_allow_html=True,
                )
            else:
                st.caption("Knowledge base not indexed yet")

        with chat_actions:
            if st.button("＋ New chat", key="new_chat_button", use_container_width=True):
                st.session_state["chat_history"] = []
                st.session_state["qa_result"] = None
                st.rerun()

        st.divider()

        # Chat history panel
        with st.container(height=590, border=False):
            if not st.session_state["chat_history"]:
                with st.chat_message("assistant"):
                    st.markdown(
                        "Hello! I'm DocuCite, your document assistant. "
                        "Upload and index your files, then ask me questions "
                        "about their content."
                    )
                    if indexed_sources:
                        st.caption(
                            "Indexed knowledge: "
                            + ", ".join(sorted(indexed_sources.keys())[:4])
                        )
                    else:
                        st.caption("No documents have been indexed yet.")

            for chat_message in st.session_state["chat_history"]:
                render_chat_message(chat_message)

        user_prompt = st.chat_input(
            "Ask a question about your documents...",
            key="docucite_chat_input",
        )

        if user_prompt:
            st.session_state["chat_history"].append(
                {
                    "role": "user",
                    "content": user_prompt,
                }
            )

            if total_records == 0:
                assistant_message = {
                    "role": "assistant",
                    "content": (
                        "Your knowledge base is empty. Please upload a document "
                        "and process it before asking questions."
                    ),
                    "sources": [],
                    "retrieved_documents": [],
                }
                st.session_state["chat_history"].append(assistant_message)
                st.rerun()

            try:
                with st.spinner("Searching your documents and asking Gemini..."):
                    result = answer_question(
                        question=user_prompt,
                        top_k=3,
                    )

                assistant_message = {
                    "role": "assistant",
                    "content": result.get("answer", "No answer was returned."),
                    "sources": result.get("sources", []),
                    "retrieved_documents": result.get("retrieved_documents", []),
                }

            except Exception as error:
                assistant_message = {
                    "role": "assistant",
                    "content": f"I couldn't answer that question because an error occurred: {error}",
                    "sources": [],
                    "retrieved_documents": [],
                }

            st.session_state["chat_history"].append(assistant_message)
            st.session_state["qa_result"] = assistant_message
            st.rerun()

        st.caption("AI can make mistakes. Verify important information against your documents.")
