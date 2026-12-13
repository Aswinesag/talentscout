from types import SimpleNamespace

import pytest

from talent_scout.processing.completeness import (
    verify_assessment_coverage,
)


def assessment(
    posting_id,
    status="completed",
):
    return SimpleNamespace(
        posting_id=posting_id,
        execution_status=status,
    )


@pytest.mark.parametrize("count", [201, 250, 400])
def test_large_volume_completion(count):
    identifiers = [f"posting-{index}" for index in range(count)]

    assessments = [assessment(identifier) for identifier in identifiers]

    coverage = verify_assessment_coverage(
        identifiers,
        assessments,
    )

    assert coverage.complete
    assert coverage.completed == count


def test_partial_execution_is_explicit():
    identifiers = [f"posting-{index}" for index in range(250)]

    assessments = [
        assessment(
            identifier,
            "completed" if index < 200 else "pending",
        )
        for index, identifier in enumerate(identifiers)
    ]

    coverage = verify_assessment_coverage(
        identifiers,
        assessments,
    )

    assert coverage.completed == 200
    assert coverage.pending == 50
    assert not coverage.complete


def test_missing_assessment_rejected():
    with pytest.raises(ValueError):
        verify_assessment_coverage(
            ["a", "b"],
            [assessment("a")],
        )


def test_missing_assessment_reported():
    coverage = verify_assessment_coverage(
        ["a", "b"],
        [assessment("a")],
        require_all_records=False,
    )

    assert coverage.missing_ids == ("b",)
    assert not coverage.complete


def test_duplicate_assessment_rejected():
    with pytest.raises(ValueError):
        verify_assessment_coverage(
            ["a"],
            [
                assessment("a"),
                assessment("a"),
            ],
        )


def test_unexpected_assessment_rejected():
    with pytest.raises(ValueError):
        verify_assessment_coverage(
            ["a"],
            [assessment("b")],
        )


def test_duplicate_expected_identifier_rejected():
    with pytest.raises(ValueError):
        verify_assessment_coverage(
            ["a", "a"],
            [assessment("a")],
        )


def test_invalid_execution_status_rejected():
    with pytest.raises(ValueError):
        verify_assessment_coverage(
            ["a"],
            [assessment("a", "unknown")],
        )
