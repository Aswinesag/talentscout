from langchain_groq import ChatGroq

from talent_scout.config import Settings, get_settings


def create_llm(
    settings: Settings | None = None,
) -> ChatGroq:
    """Construct the primary reasoning and retrieval model."""

    settings = settings or get_settings()
    settings.validate_llm_credentials()

    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=0,
        max_retries=settings.llm_max_retries,
        timeout=settings.llm_timeout_seconds,
    )


def create_relevance_llm(
    settings: Settings | None = None,
) -> ChatGroq:
    """Construct the independently configurable relevance model."""

    settings = settings or get_settings()
    settings.validate_llm_credentials()

    model = settings.resolved_relevance_model()

    return ChatGroq(
        model=model,
        api_key=settings.groq_api_key,
        temperature=0,
        max_retries=0,
        timeout=settings.llm_timeout_seconds,
    )


def create_skill_llm(
    settings: Settings | None = None,
) -> ChatGroq:
    """Construct the task-specific skill extraction model.

    Defaults to the legacy effective allocation (the relevance
    model chain) so existing deployments are unchanged.
    """

    settings = settings or get_settings()
    settings.validate_llm_credentials()

    return ChatGroq(
        model=settings.resolved_skill_model(),
        api_key=settings.groq_api_key,
        temperature=0,
        max_retries=0,
        timeout=settings.llm_timeout_seconds,
    )


def create_synthesis_llm(
    settings: Settings | None = None,
) -> ChatGroq:
    """Construct the task-specific report synthesis model.

    Defaults to the legacy effective allocation (the relevance
    model chain) so existing deployments are unchanged.
    """

    settings = settings or get_settings()
    settings.validate_llm_credentials()

    return ChatGroq(
        model=settings.resolved_synthesis_model(),
        api_key=settings.groq_api_key,
        temperature=0,
        max_retries=0,
        timeout=settings.llm_timeout_seconds,
    )
