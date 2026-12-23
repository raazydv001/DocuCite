from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config.settings import (
    GEMINI_API_KEY,
    EMBEDDING_MODEL,
    validate_config
)


def get_embeddings(task_type="RETRIEVAL_DOCUMENT"):
    """
    Create and return Gemini embedding model.

    RETRIEVAL_DOCUMENT:
        Used for embedding uploaded document chunks.

    RETRIEVAL_QUERY:
        Used for embedding user questions.
    """

    validate_config()

    try:

        embeddings = GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            google_api_key=GEMINI_API_KEY,
            task_type=task_type
        )

        return embeddings

    except Exception as e:

        raise RuntimeError(
            f"Failed to initialize Gemini embeddings: {str(e)}"
        ) from e