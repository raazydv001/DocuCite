from langchain_google_genai import ChatGoogleGenerativeAI

from config.settings import (
    GEMINI_API_KEY,
    LLM_MODEL,
    validate_config
)


def get_llm():
    """
    Create and return the Gemini LLM instance.
    """

    validate_config()

    try:

        llm = ChatGoogleGenerativeAI(
            model=LLM_MODEL,
            google_api_key=GEMINI_API_KEY,
            temperature=0.2,
            max_retries=2,
            timeout=60
        )

        return llm

    except Exception as e:

        raise RuntimeError(
            f"Failed to initialize Gemini LLM: {str(e)}"
        ) from e