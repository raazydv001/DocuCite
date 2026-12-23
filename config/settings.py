import os
from dotenv import load_dotenv

load_dotenv()


# OpenRouter configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "meta-llama/llama-3.3-70b-instruct:free"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "text-embedding-3-small"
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

    if not OPENROUTER_API_KEY:
        raise ValueError(
            "OPENROUTER_API_KEY is missing. Please configure it in .env"
        )

    if not LLM_MODEL:
        raise ValueError("LLM_MODEL is missing.")

    if not EMBEDDING_MODEL:
        raise ValueError("EMBEDDING_MODEL is missing.")

    return True