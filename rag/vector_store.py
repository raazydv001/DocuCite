
import chromadb

from config.settings import (
    CHROMA_DB_PATH,
    COLLECTION_NAME
)

from rag.embeddings import get_embeddings


# --------------------------------------------------
# Get ChromaDB Collection
# --------------------------------------------------

def get_collection():

    client = chromadb.PersistentClient(
        path=CHROMA_DB_PATH
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine"
        }
    )

    return collection


# --------------------------------------------------
# Store Document Chunks
# --------------------------------------------------

def store_chunks(chunks):

    if not chunks:
        raise ValueError("No chunks available to store.")

    # Ignore chunks containing empty text.
    valid_chunks = [
        chunk for chunk in chunks
        if isinstance(chunk, dict)
        and isinstance(chunk.get("text"), str)
        and chunk["text"].strip()
    ]

    if not valid_chunks:
        raise ValueError(
            "All document chunks are empty. Nothing to store."
        )

    collection = get_collection()

    embeddings_model = get_embeddings(
        task_type="RETRIEVAL_DOCUMENT"
    )

    total_stored = 0
    batch_size = 32

    for start in range(0, len(valid_chunks), batch_size):

        batch = valid_chunks[start:start + batch_size]

        documents = []
        metadatas = []
        ids = []

        for chunk in batch:

            documents.append(chunk["text"])

            raw_metadata = chunk.get("metadata") or {}

            # ChromaDB metadata must contain supported values.
            metadata = {
                key: value
                for key, value in raw_metadata.items()
                if value is not None
                and isinstance(value, (str, int, float, bool))
            }

            metadatas.append(metadata)

            source = metadata.get("source", "unknown")
            page = metadata.get("page", "none")
            chunk_id = metadata.get("chunk_id", 0)

            unique_id = f"{source}_{page}_{chunk_id}"

            ids.append(unique_id)

        # Generate Gemini embeddings.
        vectors = embeddings_model.embed_documents(
            documents
        )

        # Store in ChromaDB.
        collection.upsert(
            ids=ids,
            embeddings=vectors,
            documents=documents,
            metadatas=metadatas
        )

        total_stored += len(batch)

    return total_stored


# --------------------------------------------------
# Get Number of Stored Records
# --------------------------------------------------

def get_collection_count():

    collection = get_collection()

    return collection.count()


# --------------------------------------------------
# Clear All Stored Records
# --------------------------------------------------

def clear_collection():

    collection = get_collection()

    total_deleted = 0

    # Delete records in batches of 500.
    while True:

        result = collection.get(limit=500)

        ids = result.get("ids", [])

        if not ids:
            break

        collection.delete(ids=ids)

        total_deleted += len(ids)

    return total_deleted
