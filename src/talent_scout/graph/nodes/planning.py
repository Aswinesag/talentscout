import re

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

SENIORITY_PATTERN = re.compile(
    r"\b(junior|senior|lead|staff|principal|intern)\b",
    flags=re.IGNORECASE,
)

NUMERIC_LEVEL_PATTERN = re.compile(
    r"\b(?:i|ii|iii|iv|v)\b$",
    flags=re.IGNORECASE,
)

ARTIFICIAL_QUALIFIERS = (
    "(general)",
    "(all levels)",
)

SOFTWARE_ENGINEERING_EXCLUSIONS = {
    "systems engineer",
    "application engineer",
    "ai trainer",
    "data annotator",
    "model evaluator",
}


def is_acceptable_variant(
    primary_title: str,
    variant: str,
    seniority: str | None = None,
) -> bool:
    """Reject clearly inappropriate generated title variants.

    This is a deterministic precision safeguard, not a
    complete occupational classification system.
    """

    primary = " ".join(primary_title.casefold().split())

    candidate = " ".join(variant.casefold().split())

    if not candidate:
        return False

    if candidate == primary:
        return True

    # -------------------------------------------------
    # 1. Reject artificial search qualifiers
    # -------------------------------------------------

    if any(qualifier in candidate for qualifier in ARTIFICIAL_QUALIFIERS):
        return False

    # -------------------------------------------------
    # 2. Prevent unsupported seniority additions
    # -------------------------------------------------

    primary_levels = set(SENIORITY_PATTERN.findall(primary))

    if seniority:
        primary_levels.update(SENIORITY_PATTERN.findall(seniority.casefold()))

    candidate_levels = set(SENIORITY_PATTERN.findall(candidate))

    if candidate_levels - primary_levels:
        return False

    # -------------------------------------------------
    # 3. Prevent unsupported numerical job levels
    # -------------------------------------------------

    primary_numeric_level = NUMERIC_LEVEL_PATTERN.search(primary)

    candidate_numeric_level = NUMERIC_LEVEL_PATTERN.search(candidate)

    if candidate_numeric_level:
        if not primary_numeric_level:
            return False

        if candidate_numeric_level.group(0) != primary_numeric_level.group(0):
            return False

    # -------------------------------------------------
    # 4. Reject known occupational substitutions
    # -------------------------------------------------

    if primary == "software engineer" and candidate in SOFTWARE_ENGINEERING_EXCLUSIONS:
        return False

    # Backend engineering and API engineering are
    # related, but not universally equivalent.
    is_backend_primary = (
        "backend engineer" in primary
        or "back-end engineer" in primary
        or "backend developer" in primary
        or "back-end developer" in primary
    )

    return not (
        is_backend_primary
        and ("api engineer" in candidate or "api developer" in candidate)
        and "api" not in primary
    )


def normalize_titles(
    primary_title: str,
    variants: list[str],
    seniority: str | None = None,
) -> list[str]:
    """Validate and deduplicate generated title variants.

    Preserve the primary title as the highest-priority
    search title.
    """

    titles: list[str] = []

    seen: set[str] = set()

    for title in [
        primary_title,
        *variants,
    ]:
        cleaned = " ".join(title.split())

        if not cleaned:
            continue

        if not is_acceptable_variant(
            primary_title=primary_title,
            variant=cleaned,
            seniority=seniority,
        ):
            continue

        normalized = cleaned.casefold()

        if normalized in seen:
            continue

        seen.add(normalized)

        titles.append(cleaned)

        if len(titles) >= 6:
            break

    return titles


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

    # Recovery fast-path: a seeded, previously validated
    # search plan is reused without a new provider call.
    existing_plan = state.get("search_plan")

    if existing_plan is not None:
        plan = SearchPlan.model_validate(existing_plan)

        return {
            "search_plan": plan,
            "status": "ready",
            "errors": [],
        }

    # -------------------------------------------------
    # 1. Generate structured title variants
    # -------------------------------------------------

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

    if not isinstance(
        proposal,
        TitleProposal,
    ):
        raise TypeError("Expected a validated TitleProposal object.")

    # -------------------------------------------------
    # 2. Normalize and validate titles
    # -------------------------------------------------

    primary_title = " ".join(request.role.split())

    titles = normalize_titles(
        primary_title=primary_title,
        variants=proposal.title_variants,
        seniority=request.seniority,
    )

    # -------------------------------------------------
    # 3. Construct the authoritative search plan
    # -------------------------------------------------
    #
    # Operational parameters originate from validated
    # application settings rather than LLM output.
    #
    # Geography, seniority, work mode, currency and
    # additional requirements originate from the
    # validated hiring request.

    plan = SearchPlan(
        primary_title=primary_title,
        title_variants=titles,
        location=request.location,
        country_code=request.country_code,
        lookback_days=(settings.search_lookback_days),
        target_postings=(settings.search_target_postings),
        minimum_postings=(settings.search_min_postings),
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
