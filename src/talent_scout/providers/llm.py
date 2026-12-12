from langchain_groq import ChatGroq

from talent_scout.config import Settings, get_settings


def create_llm(
    settings: Settings | None = None,
) -> ChatGroq:
    """Construct the configured Groq chat model."""

    settings = settings or get_settings()
    settings.validate_llm_credentials()

    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=0,
        max_retries=settings.llm_max_retries,
        timeout=settings.llm_timeout_seconds,
    )
