import logging

from talent_scout.config import Settings, get_settings
from talent_scout.graph.state import ScoutState
from talent_scout.schemas.retrieval import (
    RetrievalStatistics,
)

logger = logging.getLogger(__name__)


def stopping_reason_warnings(
    state: ScoutState,
    statistics: dict,
    coverage: str,
    settings: Settings,
) -> list[str]:
    """Name the actual condition that stopped search broadening.

    Retrieval legitimately stops when a configured limit is
    reached; the reason is surfaced so users can distinguish a
    genuine budget limit from an empty market.
    """

    if coverage in {"target_met", "sufficient"}:
        return []

    warnings = []

    raw_postings = len(state.get("raw_postings", []))

    if raw_postings >= settings.search_max_postings:
        warnings.append(
            "Search broadening stopped: the configured maximum "
            f"of {settings.search_max_postings} retained postings "
            "was reached, so additional searches cannot add "
            "unique postings to the evidence sample."
        )

    if (
        state.get("tool_calls_used", 0) >= settings.search_max_tool_calls
        and statistics["successful_searches"] > 0
    ):
        warnings.append(
            "Search broadening stopped: the provider tool-call "
            f"budget of {settings.search_max_tool_calls} calls "
            "was exhausted."
        )

    if state.get("search_retry_count", 0) >= settings.search_max_retries:
        warnings.append(
            "Search broadening stopped: the maximum of "
            f"{settings.search_max_retries} broadening attempts "
            "was exhausted."
        )

    inference = state.get("relevance_inference_statistics", {})

    if (
        isinstance(inference, dict)
        and inference.get("remaining_calls") == 0
        and statistics["successful_searches"] > 0
    ):
        warnings.append(
            "Search broadening stopped: the relevance inference "
            "call budget was exhausted before additional postings "
            "could be assessed."
        )

    return warnings


def assess_coverage(
    state: ScoutState,
) -> dict:
    """Separate sample sufficiency from execution completeness."""

    plan = state["search_plan"]
    raw_postings = state.get("raw_postings", [])
    relevant_postings = state.get("relevant_postings", [])
    decisions = state.get("relevance_decisions", [])
    attempts = state.get("search_attempts", [])

    relevant_count = len(relevant_postings)

    completed = sum(
        record.get("execution_status") == "completed" for record in decisions
    )

    failed = sum(record.get("execution_status") == "failed" for record in decisions)

    pending = sum(record.get("execution_status") == "pending" for record in decisions)

    successful_searches = sum(
        record["status"] in {"success", "empty"} for record in attempts
    )

    failed_searches = sum(record["status"] == "failed" for record in attempts)

    incomplete = (
        failed > 0
        or pending > 0
        or bool(state.get("relevance_halted_reason"))
        or bool(state.get("retrieval_fatal_error"))
        or (successful_searches == 0 and failed_searches > 0)
    )

    if incomplete:
        coverage = "incomplete"

    elif relevant_count >= plan.target_postings:
        coverage = "target_met"

    elif relevant_count >= plan.minimum_postings:
        coverage = "sufficient"

    elif relevant_count > 0:
        coverage = "limited"

    else:
        coverage = "empty"

    statistics = RetrievalStatistics(
        tool_calls=state.get("tool_calls_used", 0),
        successful_searches=successful_searches,
        failed_searches=failed_searches,
        raw_postings_received=sum(record["received_count"] for record in attempts),
        normalized_postings=sum(record["normalized_count"] for record in attempts),
        duplicates_removed=state.get("duplicates_removed", 0),
        unique_postings=len(raw_postings),
        relevant_postings=relevant_count,
        irrelevant_postings=sum(
            record["verdict"] == "irrelevant" for record in decisions
        ),
        uncertain_postings=sum(
            record["verdict"] == "uncertain" for record in decisions
        ),
        completed_assessments=completed,
        failed_assessments=failed,
        pending_assessments=pending,
        broadening_attempts=state.get("search_retry_count", 0),
        coverage=coverage,
    )

    logger.info(
        "Coverage=%s | relevant=%s | completed=%s | failed=%s | pending=%s",
        coverage,
        relevant_count,
        completed,
        failed,
        pending,
    )

    return {
        "retrieval_statistics": (statistics.model_dump(mode="json")),
    }


def broaden_search(
    state: ScoutState,
    settings: Settings,
) -> dict:
    retry_count = state.get(
        "search_retry_count",
        0,
    )

    if retry_count >= settings.search_max_retries:
        raise RuntimeError("Search broadening limit exceeded.")

    previous_lookback = state["active_lookback_days"]

    next_lookback = min(
        previous_lookback + 30,
        90,
    )

    warnings = list(state.get("retrieval_warnings", []))

    warnings.append(
        "Insufficient relevant postings. "
        f"Expanded lookback from {previous_lookback} "
        f"to {next_lookback} days."
    )

    logger.info(
        "Broadening search: attempt %s, lookback=%s",
        retry_count + 1,
        next_lookback,
    )

    return {
        "search_retry_count": retry_count + 1,
        "active_lookback_days": next_lookback,
        # Search broadening changes the posting collection;
        # the next relevance round receives its own durable
        # checkpoint identity.
        "relevance_round": state.get("relevance_round", 0) + 1,
        "retrieval_warnings": warnings,
        "status": "broadening",
    }


def finalize_retrieval(
    state: ScoutState,
    settings: Settings | None = None,
) -> dict:
    """Finalize retrieval with explicit evidence limitations.

    ``settings`` is optional for backward compatibility with
    direct callers; when omitted the validated application
    settings are loaded so the actual stopping condition can be
    reported.
    """

    if settings is None:
        settings = get_settings()

    statistics = state["retrieval_statistics"]
    plan = state["search_plan"]

    warnings = list(state.get("retrieval_warnings", []))

    count = statistics["relevant_postings"]
    coverage = statistics["coverage"]

    completed = statistics.get("completed_assessments", 0)

    failed = statistics.get("failed_assessments", 0)

    pending = statistics.get("pending_assessments", 0)

    occupational_count = len(state.get("occupational_postings", []))

    if count < plan.target_postings:
        warnings.append(
            f"Preferred target of {plan.target_postings} "
            f"relevant postings was not reached. "
            f"Confirmed exact matches: {count}."
        )

    warnings.extend(
        stopping_reason_warnings(
            state,
            statistics,
            coverage,
            settings,
        )
    )

    if occupational_count != count:
        warnings.append(
            f"Occupational cohort: {occupational_count}; "
            f"exact-match cohort: {count}. "
            "These cohorts must be reported separately."
        )

    if coverage == "incomplete":
        warnings.append(
            "Retrieval or relevance processing was incomplete. "
            "Available confirmed postings represent partial "
            "evidence, not a complete market assessment."
        )

    if failed or pending:
        warnings.append(
            f"Assessment execution: {completed} completed, "
            f"{failed} failed, {pending} pending."
        )

    if state.get("relevance_halted_reason"):
        warnings.append(state["relevance_halted_reason"])

    if state.get("retrieval_fatal_error"):
        warnings.append(state["retrieval_fatal_error"])

    if statistics["successful_searches"] == 0:
        warnings.append(
            "No successful provider search was recorded. "
            "This cannot establish an absence of market demand."
        )

    elif statistics["raw_postings_received"] == 0:
        warnings.append(
            "Successful provider searches returned zero "
            "postings within the searched scope. "
            "This does not establish zero market demand."
        )

    if coverage in {"limited", "empty"}:
        warnings.append(
            f"Only {count} confirmed relevant postings "
            "were available. Subsequent analytics must "
            "disclose the limited sample."
        )

    semantic_uncertainty = sum(
        record["verdict"] == "uncertain"
        and record.get("execution_status") == "completed"
        for record in state.get("relevance_decisions", [])
    )

    if semantic_uncertainty:
        warnings.append(
            f"{semantic_uncertainty} completed assessments "
            "remained semantically uncertain and were "
            "excluded from the confirmed exact-match sample."
        )

    if statistics["failed_searches"]:
        warnings.append(
            "One or more provider requests failed. "
            "Retrieved evidence may be incomplete."
        )

    status = (
        "retrieval_complete"
        if coverage in {"target_met", "sufficient"}
        else "retrieval_limited"
    )

    return {
        "status": status,
        "retrieval_warnings": list(dict.fromkeys(warnings)),
    }
