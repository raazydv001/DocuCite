
import chromadb

from config.settings import (
    CHROMA_DB_PATH,
    COLLECTION_NAME
)

from rag.embeddings import get_embeddings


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


def store_chunks(chunks):

    if not chunks:
        raise ValueError("No chunks available to store.")

    collection = get_collection()

    embeddings_model = get_embeddings(
        task_type="RETRIEVAL_DOCUMENT"
    )

    total_stored = 0
    batch_size = 32

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        documents = []
        metadatas = []
        ids = []

        for chunk in batch:

            documents.append(chunk["text"])

            metadata = {
                key: value
                for key, value in chunk["metadata"].items()
                if value is not None
            }

            metadatas.append(metadata)

            source = metadata.get("source", "unknown")
            page = metadata.get("page", "none")
            chunk_id = metadata.get("chunk_id", 0)

            chunk_unique_id = (
                f"{source}_{page}_{chunk_id}"
            )

            ids.append(chunk_unique_id)

        # Convert document chunks into embeddings.
        vectors = embeddings_model.embed_documents(
            documents
        )

        # Save documents, vectors and metadata.
        collection.upsert(
            ids=ids,
            embeddings=vectors,
            documents=documents,
            metadatas=metadatas
        )

        total_stored += len(batch)

    return total_stored


def get_collection_count():

    collection = get_collection()

    return collection.count()
