import pytest
from pydantic import ValidationError

from talent_scout.analytics.aggregation import (
    analyze_market,
    resolve_reference_time,
)
from talent_scout.schemas.analytics import (
    AnalyticsContext,
    MarketAnalytics,
)


def make_context(
    reference_time,
    **overrides,
):
    values = {
        "role": "Software Engineer",
        "location": "Texas",
        "country_code": "us",
        "requested_currency": "USD",
        "lookback_days": 30,
        "reference_time": reference_time,
        "coverage": "limited",
        "retained_postings": 3,
        "completed_assessments": 3,
        "failed_assessments": 0,
        "pending_assessments": 0,
    }

    values.update(overrides)

    return AnalyticsContext.model_validate(values)


def test_cohort_isolation(
    make_analytics_posting,
    analytics_reference_time,
):
    postings = [
        make_analytics_posting("1"),
        make_analytics_posting("2"),
        make_analytics_posting("3"),
    ]

    result = analyze_market(
        exact_postings=postings[:1],
        occupational_postings=postings,
        context=make_context(analytics_reference_time),
    )

    assert result.exact_match.demand.posting_count == 1

    assert result.occupational.demand.posting_count == 3

    assert result.exact_match.compensation.total_postings == 1

    assert result.occupational.compensation.total_postings == 3


def test_invalid_cohort_subset(
    make_analytics_posting,
    analytics_reference_time,
):
    with pytest.raises(ValueError):
        analyze_market(
            exact_postings=[make_analytics_posting("1")],
            occupational_postings=[make_analytics_posting("2")],
            context=make_context(analytics_reference_time),
        )


def test_conflicting_posting_content(
    make_analytics_posting,
    analytics_reference_time,
):
    with pytest.raises(ValueError):
        analyze_market(
            exact_postings=[
                make_analytics_posting(
                    "1",
                    company="Employer A",
                )
            ],
            occupational_postings=[
                make_analytics_posting(
                    "1",
                    company="Employer B",
                )
            ],
            context=make_context(analytics_reference_time),
        )


def test_incomplete_context(
    analytics_reference_time,
):
    with pytest.raises(ValidationError):
        make_context(
            analytics_reference_time,
            completed_assessments=2,
            pending_assessments=1,
            coverage="limited",
        )


def test_incomplete_market_warning(
    make_analytics_posting,
    analytics_reference_time,
):
    posting = make_analytics_posting("1")

    result = analyze_market(
        exact_postings=[posting],
        occupational_postings=[posting],
        context=make_context(
            analytics_reference_time,
            completed_assessments=1,
            pending_assessments=2,
            coverage="incomplete",
        ),
    )

    assert any("incomplete" in warning.lower() for warning in result.limitations)


def test_empty_market(
    analytics_reference_time,
):
    result = analyze_market(
        exact_postings=[],
        occupational_postings=[],
        context=make_context(
            analytics_reference_time,
            retained_postings=0,
            completed_assessments=0,
            coverage="empty",
        ),
    )

    assert result.exact_match.demand.posting_count == 0

    assert result.exact_match.compensation.distribution is None


def test_reference_time_reproducibility(
    make_analytics_posting,
    analytics_reference_time,
):
    postings = [
        make_analytics_posting("1"),
        make_analytics_posting("2"),
    ]

    assert resolve_reference_time(postings) == analytics_reference_time


def test_market_json_roundtrip(
    make_analytics_posting,
    analytics_reference_time,
):
    posting = make_analytics_posting("1")

    original = analyze_market(
        exact_postings=[posting],
        occupational_postings=[posting],
        context=make_context(analytics_reference_time),
    )

    restored = MarketAnalytics.model_validate_json(original.model_dump_json())

    assert restored == original
