from langchain_openai import ChatOpenAI

from config.settings import (
    OPENROUTER_API_KEY,
    LLM_MODEL,
    validate_config
)


def get_llm():

    validate_config()

    try:
        llm = ChatOpenAI(
            model=LLM_MODEL,
            api_key=OPENROUTER_API_KEY,
            base_url="https://openrouter.ai/api/v1",
            temperature=0.2,
            max_retries=2,
            timeout=60
        )

        return llm

    except Exception as e:
        raise RuntimeError(
            f"Failed to initialize LLM: {str(e)}"
        ) from e