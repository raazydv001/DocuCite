
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import CHUNK_SIZE, CHUNK_OVERLAP


def split_documents(extracted_documents):

    if not extracted_documents:
        return []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len
    )

    chunks = []

    for document in extracted_documents:

        text = document.get("text", "").strip()

        if not text:
            continue

        metadata = {
            "source": document.get("source", "unknown"),
            "page": document.get("page")
        }

        document_chunks = text_splitter.split_text(text)

        for index, chunk_text in enumerate(document_chunks):

            chunks.append({
                "text": chunk_text,
                "metadata": {
                    **metadata,
                    "chunk_id": index
                }
            })

    return chunks
