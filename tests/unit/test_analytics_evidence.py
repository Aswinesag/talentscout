import pytest
from pydantic import ValidationError

from talent_scout.analytics.evidence import (
    build_evidence,
    percentage,
    validate_unique_postings,
)
from talent_scout.schemas.evidence import (
    EvidenceReference,
)


def test_percentage():
    assert percentage(1, 4) == 25.0


def test_empty_percentage():
    assert percentage(0, 0) == 0.0


@pytest.mark.parametrize(
    ("numerator", "denominator"),
    [
        (-1, 10),
        (1, -1),
        (11, 10),
    ],
)
def test_invalid_percentage(
    numerator,
    denominator,
):
    with pytest.raises(ValueError):
        percentage(
            numerator,
            denominator,
        )


def test_evidence_deduplicates_ids():
    result = build_evidence(
        metric_id="test.metric",
        cohort="exact_match",
        supporting_ids=["b", "a", "a"],
        denominator=5,
        methodology="Test methodology",
    )

    assert result.posting_ids == ["a", "b"]

    assert result.supporting_posting_count == 2


def test_evidence_rejects_invalid_count():
    with pytest.raises(ValidationError):
        EvidenceReference(
            metric_id="test.metric",
            cohort="exact_match",
            posting_ids=["a"],
            supporting_posting_count=2,
            denominator=5,
            methodology="Test methodology",
        )


def test_evidence_rejects_invalid_denominator():
    with pytest.raises(ValidationError):
        build_evidence(
            metric_id="test.metric",
            cohort="exact_match",
            supporting_ids=["a", "b"],
            denominator=1,
            methodology="Test methodology",
        )


def test_duplicate_postings_rejected(
    make_analytics_posting,
):
    posting = make_analytics_posting()

    with pytest.raises(ValueError):
        validate_unique_postings([posting, posting])
