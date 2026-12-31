import streamlit as st

from config.llm import get_llm
from document_processing.loaders import extract_document
from document_processing.chunker import split_documents

from rag.vector_store import (
    store_chunks,
    get_collection,
    get_collection_count,
    clear_collection,
    delete_document,
)
from rag.retriever import retrieve_documents
from rag.pipeline import answer_question


# --------------------------------------------------
# Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="DocuCite | Document Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# --------------------------------------------------
# Custom styling: stronger contrast and consistent layout
# --------------------------------------------------
st.markdown(
    """
    <style>
        :root {
            --dc-bg: #f3f6fb;
            --dc-panel: #ffffff;
            --dc-ink: #172033;
            --dc-muted: #586579;
            --dc-soft: #eef3fa;
            --dc-line: #d9e1ec;
            --dc-blue: #2457d6;
            --dc-blue-dark: #1946b5;
            --dc-green: #137a50;
            --dc-green-bg: #e8f6ef;
            --dc-red: #a52828;
        }

        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background: var(--dc-bg) !important;
            color: var(--dc-ink) !important;
        }

        .block-container {
            max-width: 1900px;
            padding-top: 1.1rem;
            padding-bottom: 2rem;
            padding-left: 1.4rem;
            padding-right: 1.4rem;
        }

        [data-testid="stHeader"] {
            background: transparent !important;
        }

        /* Main text: readable on light backgrounds */
        .stMarkdown,
        .stMarkdown p,
        .stMarkdown li,
        .stMarkdown strong,
        .stText,
        label,
        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"],
        [data-testid="stMetricDelta"] {
            color: var(--dc-ink) !important;
        }

        h1, h2, h3, h4 {
            color: var(--dc-ink) !important;
            letter-spacing: -0.025em;
        }

        h1 { font-size: 1.85rem !important; }
        h2 { font-size: 1.35rem !important; }
        h3 { font-size: 1.08rem !important; }

        [data-testid="stCaptionContainer"],
        .stCaption,
        .muted-text {
            color: var(--dc-muted) !important;
        }

        /* Cards and panels */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--dc-panel) !important;
            border: 1px solid var(--dc-line) !important;
            border-radius: 16px !important;
            box-shadow: 0 3px 12px rgba(23, 32, 51, 0.045);
        }

        [data-testid="stHorizontalBlock"] {
            gap: 1rem;
        }

        /* Buttons */
        div.stButton > button {
            min-height: 2.65rem;
            border-radius: 10px !important;
            border: 1px solid #cbd5e1 !important;
            background: #ffffff !important;
            color: #172033 !important;
            font-weight: 650 !important;
            transition: all 120ms ease-in-out;
        }

        div.stButton > button:hover {
            border-color: var(--dc-blue) !important;
            color: var(--dc-blue-dark) !important;
            background: #f2f6ff !important;
        }

        div.stButton > button[kind="primary"],
        div.stButton > button[data-testid="baseButton-primary"] {
            background: var(--dc-blue) !important;
            border: 1px solid var(--dc-blue) !important;
            color: #ffffff !important;
        }

        div.stButton > button[kind="primary"]:hover,
        div.stButton > button[data-testid="baseButton-primary"]:hover {
            background: var(--dc-blue-dark) !important;
            border-color: var(--dc-blue-dark) !important;
            color: #ffffff !important;
        }

        div.stButton > button:disabled {
            background: #edf0f5 !important;
            color: #7b8494 !important;
            border-color: #dce2eb !important;
        }

        /* Upload zone */
        [data-testid="stFileUploaderDropzone"] {
            background: #f8faff !important;
            border: 2px dashed #9eafc8 !important;
            border-radius: 13px !important;
        }

        [data-testid="stFileUploaderDropzone"] * {
            color: #26344a !important;
        }

        [data-testid="stFileUploaderDropzone"] button {
            background: #ffffff !important;
            color: var(--dc-blue-dark) !important;
            border: 1px solid #b9c8df !important;
        }

        /* Inputs */
        input, textarea,
        [data-baseweb="input"] input,
        [data-baseweb="textarea"] textarea {
            background: #ffffff !important;
            color: var(--dc-ink) !important;
            border-color: #cbd5e1 !important;
            caret-color: var(--dc-blue) !important;
        }

        input::placeholder,
        textarea::placeholder {
            color: #69778c !important;
            opacity: 1 !important;
        }

        [data-testid="stChatInput"] {
            background: #ffffff !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 13px !important;
        }

        [data-testid="stChatInput"] textarea {
            color: var(--dc-ink) !important;
        }

        /* Chat messages and ChatGPT-like answer formatting */
        [data-testid="stChatMessage"] {
            background: #ffffff !important;
            border: 1px solid #e0e6ef !important;
            border-radius: 14px !important;
            padding: 0.9rem 1rem !important;
            margin-bottom: 0.8rem !important;
        }

        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
            color: var(--dc-ink) !important;
            font-size: 0.94rem !important;
            line-height: 1.72 !important;
        }

        [data-testid="stChatMessage"] p,
        [data-testid="stChatMessage"] li {
            color: var(--dc-ink) !important;
            line-height: 1.72 !important;
            margin-bottom: 0.55rem !important;
        }

        [data-testid="stChatMessage"] h1,
        [data-testid="stChatMessage"] h2,
        [data-testid="stChatMessage"] h3,
        [data-testid="stChatMessage"] h4 {
            color: #172033 !important;
            font-weight: 750 !important;
            letter-spacing: -0.02em !important;
            margin-top: 1rem !important;
            margin-bottom: 0.55rem !important;
        }

        [data-testid="stChatMessage"] h1 { font-size: 1.35rem !important; }
        [data-testid="stChatMessage"] h2 { font-size: 1.2rem !important; }
        [data-testid="stChatMessage"] h3 { font-size: 1.05rem !important; }

        [data-testid="stChatMessage"] ul,
        [data-testid="stChatMessage"] ol {
            padding-left: 1.45rem !important;
            margin-top: 0.35rem !important;
            margin-bottom: 0.8rem !important;
        }

        [data-testid="stChatMessage"] blockquote {
            border-left: 3px solid #4775df !important;
            background: #f4f7fd !important;
            padding: 0.55rem 0.85rem !important;
            border-radius: 0 8px 8px 0 !important;
            color: #35445d !important;
        }

        [data-testid="stChatMessage"] pre {
            background: #101827 !important;
            border: 1px solid #26344a !important;
            border-radius: 10px !important;
            padding: 0.9rem !important;
        }

        [data-testid="stChatMessage"] pre code {
            color: #f1f5f9 !important;
            background: transparent !important;
        }

        [data-testid="stChatMessage"] code:not(pre code) {
            background: #eef2f8 !important;
            color: #173e94 !important;
            padding: 0.12rem 0.35rem !important;
            border-radius: 5px !important;
        }

        [data-testid="stChatMessage"] table {
            width: 100% !important;
            border-collapse: collapse !important;
            font-size: 0.88rem !important;
        }

        [data-testid="stChatMessage"] th {
            background: #eef3fb !important;
            color: #172033 !important;
            font-weight: 750 !important;
            text-align: left !important;
        }

        [data-testid="stChatMessage"] th,
        [data-testid="stChatMessage"] td {
            border: 1px solid #dce4ef !important;
            padding: 0.5rem 0.65rem !important;
            color: #26344a !important;
        }

        [data-testid="stChatMessage"] hr {
            border-color: #e1e7f0 !important;
            margin: 0.9rem 0 !important;
        }

        /* Expanders, metrics and dividers */
        [data-testid="stExpander"] {
            border: 1px solid var(--dc-line) !important;
            border-radius: 11px !important;
            background: #ffffff !important;
        }

        [data-testid="stMetric"] {
            background: #f8faff;
            border: 1px solid #e0e7f1;
            border-radius: 12px;
            padding: 0.65rem 0.8rem;
        }

        [data-testid="stMetricLabel"] {
            color: #526176 !important;
        }

        [data-testid="stMetricValue"] {
            color: #14213a !important;
            font-weight: 750 !important;
        }

        hr {
            border-color: #e2e8f0 !important;
        }

        /* App-specific labels */
        .dc-eyebrow {
            color: #526176;
            font-size: 0.69rem;
            font-weight: 800;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            margin: 0 0 0.35rem 0;
        }

        .dc-brand {
            color: #15213a;
            font-size: 1.38rem;
            line-height: 1.2;
            font-weight: 800;
            letter-spacing: -0.04em;
            margin: 0;
        }

        .dc-subtitle {
            color: #586579;
            font-size: 0.84rem;
            margin-top: 0.25rem;
        }

        .dc-status {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.32rem 0.62rem;
            background: var(--dc-green-bg);
            color: var(--dc-green);
            border: 1px solid #bce5ce;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 750;
        }

        .dc-status-dot {
            width: 7px;
            height: 7px;
            background: #15935f;
            border-radius: 50%;
            display: inline-block;
        }

        .dc-step {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            color: #36445b;
            font-size: 0.82rem;
            margin: 0.3rem 0;
        }

        .dc-step-number {
            width: 1.45rem;
            height: 1.45rem;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            border-radius: 50%;
            background: #e9efff;
            color: #214eb9;
            font-size: 0.73rem;
            font-weight: 800;
        }

        .dc-empty {
            background: #f7f9fd;
            border: 1px dashed #cbd5e1;
            border-radius: 13px;
            padding: 1rem;
            color: #536176;
            text-align: center;
        }

        @media (max-width: 1100px) {
            .block-container {
                padding-left: 0.8rem;
                padding-right: 0.8rem;
            }
        }

        @media (max-width: 760px) {
            .block-container {
                padding-top: 0.6rem;
                padding-left: 0.55rem;
                padding-right: 0.55rem;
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
    if size_in_bytes < 1024:
        return f"{size_in_bytes} B"
    if size_in_bytes < 1024 * 1024:
        return f"{size_in_bytes / 1024:.1f} KB"
    return f"{size_in_bytes / (1024 * 1024):.1f} MB"


def get_indexed_sources():
    """Return indexed filenames and their stored chunk counts."""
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
    """Render source references separately from the generated answer."""
    if not sources:
        return

    st.markdown("**Sources**")
    for source in sources:
        source_name = source.get("source", "Unknown")
        page_number = source.get("page")
        if page_number is not None:
            st.caption(f"📄 {source_name}  ·  Page {page_number}")
        else:
            st.caption(f"📄 {source_name}")


def render_chat_message(message):
    """Render assistant responses as Markdown (headings, lists, tables and code)."""
    with st.chat_message(message["role"]):
        # Gemini's answer is Markdown generated by the RAG prompt.
        # unsafe_allow_html=False keeps model output from injecting HTML.
        st.markdown(message["content"], unsafe_allow_html=False)

        if message.get("sources"):
            st.divider()
            render_sources(message["sources"])

        retrieved = message.get("retrieved_documents") or []
        if retrieved:
            with st.expander("View retrieved document chunks"):
                for index, document in enumerate(retrieved, start=1):
                    metadata = document.get("metadata") or {}
                    source_name = metadata.get("source", "Unknown")
                    page_number = metadata.get("page")
                    heading = f"Chunk {index} · {source_name}"
                    if page_number is not None:
                        heading += f" · Page {page_number}"

                    st.markdown(f"**{heading}**")
                    st.write(document.get("text", ""))
                    distance = document.get("distance")
                    if distance is not None:
                        st.caption(f"Cosine distance: {distance:.4f}")


# --------------------------------------------------
# Database status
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
# App header
# --------------------------------------------------
header_left, header_right = st.columns([0.72, 0.28], vertical_alignment="center")

with header_left:
    st.markdown(
        "<p class='dc-brand'>📚 DocuCite</p>"
        "<p class='dc-subtitle'>Your private document knowledge workspace</p>",
        unsafe_allow_html=True,
    )

with header_right:
    if database_error:
        st.error("Database unavailable")
    elif total_records > 0:
        st.markdown(
            "<div style='text-align:right'>"
            "<span class='dc-status'><span class='dc-status-dot'></span>Knowledge base ready</span>"
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div style='text-align:right'>"
            "<span style='display:inline-block;padding:.32rem .62rem;border-radius:999px;"
            "background:#fff7e8;border:1px solid #f0d8a8;color:#80550b;"
            "font-size:.75rem;font-weight:750'>No documents indexed</span>"
            "</div>",
            unsafe_allow_html=True,
        )

if st.session_state.get("ui_notice"):
    st.success(st.session_state.pop("ui_notice"))

st.markdown(
    "<div style='height:1px;background:#dfe6f0;margin:.65rem 0 1rem 0'></div>",
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Three-panel workspace
# --------------------------------------------------
nav_col, knowledge_col, assistant_col = st.columns(
    [0.19, 0.39, 0.42],
    gap="medium",
)


# ==================================================
# LEFT PANEL: Navigation, status and tools
# ==================================================
with nav_col:
    with st.container(border=True):
        st.markdown("<p class='dc-eyebrow'>Workspace</p>", unsafe_allow_html=True)
        st.markdown("### Home")
        st.caption("Manage your indexed knowledge and assistant settings.")

        st.divider()
        st.markdown("<p class='dc-eyebrow'>Knowledge base overview</p>", unsafe_allow_html=True)

        metric_col1, metric_col2 = st.columns(2)
        with metric_col1:
            st.metric("Documents", len(indexed_sources))
        with metric_col2:
            st.metric("Chunks", total_records)

        if database_error:
            st.error(f"ChromaDB error: {database_error}")
        elif total_records > 0:
            st.success("Vector search is ready")
        else:
            st.info("Your knowledge base is empty")

        st.divider()
        st.markdown("<p class='dc-eyebrow'>Quick guide</p>", unsafe_allow_html=True)
        st.markdown(
            "<div class='dc-step'><span class='dc-step-number'>1</span> Upload a document</div>"
            "<div class='dc-step'><span class='dc-step-number'>2</span> Process and index it</div>"
            "<div class='dc-step'><span class='dc-step-number'>3</span> Ask questions in chat</div>",
            unsafe_allow_html=True,
        )

        st.divider()
        with st.expander("Settings and developer tools"):
            st.markdown("**Gemini connection test**")
            test_question = st.text_input(
                "Test prompt",
                value="Reply with: Gemini connection successful.",
                key="gemini_test_prompt",
            )

            if st.button(
                "Test Gemini connection",
                key="test_gemini_button",
                use_container_width=True,
            ):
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

            if st.button(
                "Run semantic search",
                key="diagnostic_search_button",
                use_container_width=True,
            ):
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
                                metadata = result.get("metadata") or {}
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
            st.caption("Delete all indexed chunks from ChromaDB. Original files are not deleted.")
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
# CENTER PANEL: Upload, indexing and document list
# ==================================================
with knowledge_col:
    with st.container(border=True):
        st.markdown("<p class='dc-eyebrow'>Your files</p>", unsafe_allow_html=True)
        st.title("Knowledge Base")
        st.caption("Upload documents and make their content searchable by DocuCite.")

        st.markdown("**Add documents**")
        uploaded_files = st.file_uploader(
            "Drag and drop files here, or browse your computer",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
            help="Supported formats: PDF, TXT and DOCX.",
            key="knowledge_file_uploader",
            label_visibility="visible",
        )

        if uploaded_files:
            st.caption(f"{len(uploaded_files)} file(s) ready to process")
            for uploaded_file in uploaded_files:
                file_columns = st.columns([0.72, 0.28])
                with file_columns[0]:
                    st.write(f"📄 {uploaded_file.name}")
                with file_columns[1]:
                    st.caption(format_file_size(uploaded_file.size))

        if st.button(
            "Process and index documents",
            type="primary",
            disabled=not uploaded_files,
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
                st.warning(
                    "No readable text was extracted. Check that the files "
                    "contain selectable text. Scanned PDFs need OCR."
                )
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
                        st.session_state["ui_notice"] += (
                            f" {len(failed_files)} file(s) could not be processed."
                        )
                    st.rerun()

                except Exception as error:
                    status_area.empty()
                    st.error("Document processing or indexing failed.")
                    st.exception(error)

        st.divider()
        st.markdown("<p class='dc-eyebrow'>Library</p>", unsafe_allow_html=True)
        library_header_left, library_header_right = st.columns([0.68, 0.32])
        with library_header_left:
            st.subheader("Indexed documents")
        with library_header_right:
            st.caption(f"{len(indexed_sources)} files · {total_records} chunks")

        if indexed_sources:
            for source_name, chunk_count in sorted(indexed_sources.items()):
                with st.container(border=True):
                    row_columns = st.columns(
                        [0.43, 0.18, 0.17, 0.22],
                        vertical_alignment="center",
                    )
                    extension = (
                        source_name.rsplit(".", 1)[-1].upper()
                        if "." in source_name else "FILE"
                    )

                    with row_columns[0]:
                        st.markdown(f"**📄 {source_name}**")
                        st.caption(f"{extension} document")

                    with row_columns[1]:
                        st.markdown(":green[● Indexed]")

                    with row_columns[2]:
                        st.caption(f"{chunk_count} chunks")

                    with row_columns[3]:
                        # Per-document deletion is scoped to the exact source filename.
                        with st.popover("Manage", use_container_width=True):
                            st.markdown(f"**{source_name}**")
                            st.caption(
                                f"This removes its {chunk_count} indexed chunk(s) "
                                "from ChromaDB. Your original file is not deleted."
                            )
                            confirm_key = f"confirm_delete_{source_name}"
                            confirm_delete = st.checkbox(
                                "Confirm deletion",
                                key=confirm_key,
                            )

                            if st.button(
                                "Delete indexed document",
                                type="primary",
                                disabled=not confirm_delete,
                                key=f"delete_document_{source_name}",
                                use_container_width=True,
                            ):
                                try:
                                    deleted_count = delete_document(source_name)

                                    # Remove this document from the current in-memory previews.
                                    st.session_state["extracted_documents"] = [
                                        document
                                        for document in st.session_state["extracted_documents"]
                                        if document.get("source") != source_name
                                    ]
                                    st.session_state["document_chunks"] = [
                                        chunk
                                        for chunk in st.session_state["document_chunks"]
                                        if (chunk.get("metadata") or {}).get("source") != source_name
                                    ]

                                    # Clear old answers so citations to deleted files are not left visible.
                                    st.session_state["chat_history"] = []
                                    st.session_state["qa_result"] = None
                                    st.session_state["ui_notice"] = (
                                        f"Deleted {source_name}: {deleted_count} indexed chunk(s) removed. "
                                        "The original file on your computer was not deleted."
                                    )
                                    if confirm_key in st.session_state:
                                        del st.session_state[confirm_key]
                                    st.rerun()

                                except Exception as error:
                                    st.error("Could not delete this indexed document.")
                                    st.exception(error)
        else:
            st.markdown(
                "<div class='dc-empty'>"
                "<strong>Your knowledge base is empty</strong><br>"
                "Upload a PDF, TXT or DOCX file above, then process it to get started."
                "</div>",
                unsafe_allow_html=True,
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
        assistant_header, chat_actions = st.columns([0.72, 0.28], vertical_alignment="center")

        with assistant_header:
            st.markdown("<p class='dc-eyebrow'>Ask your knowledge base</p>", unsafe_allow_html=True)
            st.markdown("### ✨ DocuCite Assistant")
            if total_records > 0:
                st.markdown(
                    "<span class='dc-status'><span class='dc-status-dot'></span>RAG active</span>",
                    unsafe_allow_html=True,
                )
            else:
                st.caption("Index a document to activate document Q&A.")

        with chat_actions:
            if st.button(
                "＋ New chat",
                key="new_chat_button",
                use_container_width=True,
            ):
                st.session_state["chat_history"] = []
                st.session_state["qa_result"] = None
                st.rerun()

        st.divider()

        with st.container(height=590, border=False):
            if not st.session_state["chat_history"]:
                with st.chat_message("assistant"):
                    st.markdown(
                        "Hello! I'm DocuCite, your document assistant. "
                        "I can answer questions using the files in your knowledge base."
                    )
                    if indexed_sources:
                        st.caption(
                            "Available documents: "
                            + ", ".join(sorted(indexed_sources.keys())[:4])
                        )
                    else:
                        st.caption("Start by uploading and indexing a document in the middle panel.")

                    st.markdown("**Try asking:**")
                    st.markdown(
                        "- Summarize this document.\n"
                        "- What are the key points?\n"
                        "- Explain a specific concept from my notes."
                    )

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
                    "content": (
                        "I couldn't answer that question because an error occurred: "
                        f"{error}"
                    ),
                    "sources": [],
                    "retrieved_documents": [],
                }

            st.session_state["chat_history"].append(assistant_message)
            st.session_state["qa_result"] = assistant_message
            st.rerun()

        st.caption(
            "DocuCite uses your indexed documents to answer. "
            "Check the source references for important information."
        )
