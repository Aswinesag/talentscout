import pytest

from talent_scout.processing.assessment_cache import (
    assessment_statistics,
    load_completed_assessments,
)
from talent_scout.schemas.retrieval import (
    RelevanceDecision,
)


def make_record(
    posting_id="job-1",
    verdict="uncertain",
    execution_status="completed",
    policy_version="2.1",
):
    return {
        "posting_id": posting_id,
        "verdict": verdict,
        "occupational_verdict": verdict,
        "reason": "Test assessment.",
        "policy_version": policy_version,
        "execution_status": execution_status,
    }


def test_completed_assessment_reused():
    result = load_completed_assessments([make_record()])

    assert "job-1" in result


@pytest.mark.parametrize(
    "status",
    ["failed", "pending"],
)
def test_unfinished_assessment_not_reused(status):
    result = load_completed_assessments([make_record(execution_status=status)])

    assert result == {}


def test_completed_semantic_uncertainty_reused():
    result = load_completed_assessments(
        [
            make_record(
                verdict="uncertain",
                execution_status="completed",
            )
        ]
    )

    assert result["job-1"].verdict == "uncertain"


def test_legacy_record_not_reused():
    record = make_record()

    del record["execution_status"]

    assert load_completed_assessments([record]) == {}


def test_incompatible_policy_not_reused():
    result = load_completed_assessments([make_record(policy_version="legacy")])

    assert result == {}


def test_assessment_statistics():
    records = [
        make_record(
            posting_id="job-1",
            execution_status="completed",
        ),
        make_record(
            posting_id="job-2",
            execution_status="failed",
        ),
        make_record(
            posting_id="job-3",
            execution_status="pending",
        ),
    ]

    decisions = [RelevanceDecision.model_validate(record) for record in records]

    assert assessment_statistics(decisions) == {
        "completed_assessments": 1,
        "failed_assessments": 1,
        "pending_assessments": 1,
    }


def test_empty_assessment_statistics():
    assert assessment_statistics([]) == {
        "completed_assessments": 0,
        "failed_assessments": 0,
        "pending_assessments": 0,
    }
