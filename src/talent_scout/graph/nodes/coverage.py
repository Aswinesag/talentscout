import logging

from talent_scout.config import Settings
from talent_scout.graph.state import ScoutState
from talent_scout.schemas.retrieval import (
    RetrievalStatistics,
)

logger = logging.getLogger(__name__)


def assess_coverage(
    state: ScoutState,
) -> dict:
    plan = state["search_plan"]

    raw_postings = state.get("raw_postings", [])
    relevant_postings = state.get(
        "relevant_postings",
        [],
    )

    decisions = state.get(
        "relevance_decisions",
        [],
    )

    attempts = state.get("search_attempts", [])

    relevant_count = len(relevant_postings)

    if relevant_count >= plan.target_postings:
        coverage = "target_met"
    elif relevant_count >= plan.minimum_postings:
        coverage = "sufficient"
    elif relevant_count > 0:
        coverage = "limited"
    else:
        coverage = "empty"

    statistics = RetrievalStatistics(
        tool_calls=state.get("tool_calls_used", 0),
        successful_searches=sum(
            record["status"] in {"success", "empty"} for record in attempts
        ),
        failed_searches=sum(record["status"] == "failed" for record in attempts),
        raw_postings_received=sum(record["received_count"] for record in attempts),
        normalized_postings=sum(record["normalized_count"] for record in attempts),
        duplicates_removed=state.get(
            "duplicates_removed",
            0,
        ),
        unique_postings=len(raw_postings),
        relevant_postings=relevant_count,
        irrelevant_postings=sum(
            record["verdict"] == "irrelevant" for record in decisions
        ),
        uncertain_postings=sum(
            record["verdict"] == "uncertain" for record in decisions
        ),
        broadening_attempts=state.get(
            "search_retry_count",
            0,
        ),
        coverage=coverage,
    )

    logger.info(
        "Coverage=%s | relevant=%s | target=%s | minimum=%s",
        coverage,
        relevant_count,
        plan.target_postings,
        plan.minimum_postings,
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
        "retrieval_warnings": warnings,
        "status": "broadening",
    }


def finalize_retrieval(
    state: ScoutState,
) -> dict:
    statistics = state["retrieval_statistics"]

    warnings = list(state.get("retrieval_warnings", []))

    count = statistics["relevant_postings"]

    plan = state["search_plan"]

    if count < plan.target_postings:
        warnings.append(
            f"Preferred target of "
            f"{plan.target_postings} relevant postings "
            f"was not reached. "
            f"Collected {count} confirmed exact matches."
        )

    cohort_statistics = state.get(
        "cohort_statistics",
        {},
    )

    occupational_count = cohort_statistics.get(
        "occupational_postings",
        0,
    )

    if occupational_count > count:
        warnings.append(
            f"{occupational_count} occupationally relevant "
            f"postings were identified, including {count} "
            "confirmed exact hiring matches. "
            "These cohorts must be reported separately."
        )

    if state.get("relevance_halted_reason"):
        warnings.append(
            "Relevance inference terminated before all "
            "semantic assessments could be completed."
        )

    if statistics["successful_searches"] == 0:
        warnings.append(
            "No successful provider search was recorded. "
            "The absence of retrieved evidence cannot "
            "establish an absence of market demand."
        )

    elif statistics["raw_postings_received"] == 0:
        warnings.append(
            "Successful provider searches returned zero "
            "postings within the searched scope. "
            "This does not establish zero market demand."
        )

    if statistics["coverage"] in {
        "limited",
        "empty",
    }:
        warnings.append(
            f"Only {count} confirmed relevant postings "
            "were available. Subsequent market analysis "
            "must disclose the limited evidence."
        )

    uncertain = statistics["uncertain_postings"]

    if uncertain:
        warnings.append(
            f"{uncertain} postings were excluded from "
            "the confirmed sample because relevance "
            "could not be established."
        )

    if statistics["failed_searches"]:
        warnings.append(
            "One or more provider requests failed. "
            "Retrieved evidence may be incomplete."
        )

    if statistics["successful_searches"] == 0 and statistics["failed_searches"] > 0:
        warnings.append(
            "No provider search completed successfully. "
            "This must not be interpreted as zero "
            "market demand."
        )

    status = (
        "retrieval_complete"
        if statistics["coverage"]
        in {
            "target_met",
            "sufficient",
        }
        else "retrieval_limited"
    )

    return {
        "status": status,
        "retrieval_warnings": list(dict.fromkeys(warnings)),
    }
