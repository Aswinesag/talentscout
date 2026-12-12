from langchain_core.language_models.chat_models import (
    BaseChatModel,
)
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)

from talent_scout.config import Settings
from talent_scout.graph.state import ScoutState
from talent_scout.prompts.planning import PLANNING_PROMPT
from talent_scout.schemas.search import (
    SearchPlan,
    TitleProposal,
)


def normalize_titles(
    primary_title: str,
    variants: list[str],
) -> list[str]:
    """Deduplicate title variants while preserving priority."""

    titles: list[str] = []
    seen: set[str] = set()

    for title in [
        primary_title,
        *variants,
    ]:
        cleaned = " ".join(title.split())

        if not cleaned:
            continue

        normalized = cleaned.casefold()

        if normalized in seen:
            continue

        seen.add(normalized)
        titles.append(cleaned)

    return titles[:6]


def plan_search(
    state: ScoutState,
    llm: BaseChatModel,
    settings: Settings,
) -> dict:
    """Generate and validate a controlled search plan."""

    request = state.get("hiring_request")

    if request is None:
        raise ValueError("Hiring request is missing from graph state.")

    if not all(
        [
            request.role,
            request.location,
            request.country_code,
        ]
    ):
        raise ValueError("Cannot plan an incomplete hiring request.")

    structured_llm = llm.with_structured_output(
        TitleProposal,
        method="json_schema",
    )

    proposal = structured_llm.invoke(
        [
            SystemMessage(content=PLANNING_PROMPT),
            HumanMessage(content=request.model_dump_json()),
        ]
    )

    if not isinstance(proposal, TitleProposal):
        raise TypeError("Expected a validated TitleProposal object.")

    primary_title = " ".join(request.role.split())

    titles = normalize_titles(
        primary_title,
        proposal.title_variants,
    )

    # Operational parameters come from validated settings,
    # not from unrestricted LLM output.

    plan = SearchPlan(
        primary_title=primary_title,
        title_variants=titles,
        location=request.location,
        country_code=request.country_code,
        lookback_days=settings.search_lookback_days,
        target_postings=settings.search_target_postings,
        minimum_postings=settings.search_min_postings,
        seniority=request.seniority,
        work_mode=request.work_mode,
        currency=request.currency,
        details=request.details,
    )

    return {
        "search_plan": plan,
        "status": "ready",
        "errors": [],
    }
