from langchain_core.language_models.chat_models import (
    BaseChatModel,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from talent_scout.config import Settings, get_settings


def create_llm(
    settings: Settings | None = None,
) -> BaseChatModel:
    """Construct the configured LangChain chat model."""

    settings = settings or get_settings()
    settings.validate_llm_credentials()

    if settings.llm_provider == "gemini":
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
            temperature=0,
            max_retries=settings.llm_max_retries,
            timeout=settings.llm_timeout_seconds,
        )

    if settings.llm_provider == "groq":
        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=0,
            max_retries=settings.llm_max_retries,
            timeout=settings.llm_timeout_seconds,
        )

    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")
