from typing import Literal

from talent_scout.config import Settings
from talent_scout.graph.state import ScoutState

AssessmentRoute = Literal[
    "clarify",
    "plan",
    "unresolved",
    "end",
]

ClarificationRoute = Literal[
    "assess",
    "end",
]

CoverageRoute = Literal[
    "broaden",
    "finalize",
]


def after_assessment(
    state: ScoutState,
    max_rounds: int,
) -> AssessmentRoute:
    if state.get("status") == "failed":
        return "end"

    if not state.get("clarification_questions"):
        return "plan"

    if state.get("clarification_rounds", 0) >= max_rounds:
        return "unresolved"

    return "clarify"


def after_clarification(
    state: ScoutState,
) -> ClarificationRoute:
    if state.get("status") in {
        "needs_input",
        "failed",
    }:
        return "end"

    return "assess"


def after_coverage(
    state: ScoutState,
    settings: Settings,
) -> CoverageRoute:
    statistics = state["retrieval_statistics"]

    if statistics["coverage"] in {
        "target_met",
        "sufficient",
    }:
        return "finalize"

    if state.get("retrieval_fatal_error"):
        return "finalize"

    if state.get("relevance_halted_reason"):
        return "finalize"

    inference = state.get(
        "relevance_inference_statistics",
        {},
    )

    if inference and inference.get("remaining_calls") == 0:
        return "finalize"
    if state.get("search_retry_count", 0) >= settings.search_max_retries:
        return "finalize"

    if state.get("tool_calls_used", 0) >= settings.search_max_tool_calls:
        return "finalize"

    if len(state.get("raw_postings", [])) >= settings.search_max_postings:
        return "finalize"

    if state.get("active_lookback_days", 30) >= 90:
        return "finalize"

    return "broaden"
