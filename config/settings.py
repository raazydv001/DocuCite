import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


# Gemini API configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_API_BASE_URL = os.getenv(
    "GEMINI_API_BASE_URL",
    "https://generativelanguage.googleapis.com"
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "gemini-3.5-flash-lite"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "gemini-embedding-001"
)


# ChromaDB configuration
CHROMA_DB_PATH = os.getenv(
    "CHROMA_DB_PATH",
    "./chroma_db"
)

COLLECTION_NAME = os.getenv(
    "COLLECTION_NAME",
    "docucite"
)


def validate_config():
    """
    Validate Gemini API configuration.
    """

    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing. "
            "Please configure it in .env"
        )

    if not LLM_MODEL:
        raise ValueError("LLM_MODEL is missing.")

    if not EMBEDDING_MODEL:
        raise ValueError("EMBEDDING_MODEL is missing.")

    return True