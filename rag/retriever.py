
from rag.vector_store import get_collection
from rag.embeddings import get_embeddings


def retrieve_documents(question, top_k=3):

    if not question or not question.strip():
        raise ValueError("Please enter a valid question.")

    collection = get_collection()

    if collection.count() == 0:
        return []

    # Generate embedding for the user's question.
    embeddings_model = get_embeddings(
        task_type="RETRIEVAL_QUERY"
    )

    query_vector = embeddings_model.embed_query(
        question
    )

    # Search ChromaDB for similar document chunks.
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_documents = []

    for index, document in enumerate(
        results["documents"][0]
    ):

        retrieved_documents.append({
            "text": document,
            "metadata": results["metadatas"][0][index],
            "distance": results["distances"][0][index]
        })

    return retrieved_documents
