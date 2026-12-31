
from rag.vector_store import get_collection
from rag.embeddings import get_embeddings


def retrieve_documents(question, top_k=3):

    if not question or not question.strip():
        raise ValueError("Please enter a valid question.")

    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    collection = get_collection()

    # Check whether ChromaDB contains documents.
    total_records = collection.count()

    if total_records == 0:
        return []

    # Generate embedding for the user's question.
    embeddings_model = get_embeddings(
        task_type="RETRIEVAL_QUERY"
    )

    query_vector = embeddings_model.embed_query(
        question
    )

    # Search for similar document chunks.
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, total_records),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_documents = []

    if not results["documents"] or not results["documents"][0]:
        return []

    for index, document in enumerate(results["documents"][0]):

        retrieved_documents.append({
            "text": document,
            "metadata": results["metadatas"][0][index],
            "distance": results["distances"][0][index]
        })

    return retrieved_documents
