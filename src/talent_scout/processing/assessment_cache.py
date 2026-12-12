from collections.abc import Iterable

from talent_scout.schemas.retrieval import (
    RelevanceDecision,
)


def load_completed_assessments(
    records: Iterable[dict],
    policy_version: str = "2.1",
) -> dict[str, RelevanceDecision]:
    """Load explicitly completed, compatible assessments."""

    completed = {}

    for record in records:
        if record.get("policy_version") != policy_version:
            continue

        # Legacy records lack execution status.
        # Reassess them rather than assume completion.
        if record.get("execution_status") != "completed":
            continue

        decision = RelevanceDecision.model_validate(record)

        completed[decision.posting_id] = decision

    return completed


def assessment_statistics(
    decisions: Iterable[RelevanceDecision],
) -> dict[str, int]:
    """Count execution outcomes independently of verdicts."""

    statistics = {
        "completed_assessments": 0,
        "failed_assessments": 0,
        "pending_assessments": 0,
    }

    for decision in decisions:
        key = f"{decision.execution_status}_assessments"

        statistics[key] += 1

    return statistics
