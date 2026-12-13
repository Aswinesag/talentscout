"""Compensation reporting accuracy tests (Phase 5D/D2).

Salary information is provider-reported: employer provenance is
not independently verified, and small samples must never be
presented as reliable market salary ranges.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from talent_scout.analytics.aggregation import analyze_market
from talent_scout.reporting.recommendations import build_compensation_recommendation
from talent_scout.schemas.analytics import AnalyticsContext
from talent_scout.schemas.brief import EvidenceCatalog, EvidenceMetric
from talent_scout.schemas.posting import JobPosting

REFERENCE_TIME = datetime(2025, 6, 1, 12, 0, 0, tzinfo=UTC)


def metric(
    identifier,
    category,
    kind,
    *,
    label=None,
    count=0,
    denominator=20,
    confidence="Medium",
    limitations=None,
    **kwargs,
):
    return EvidenceMetric(
        evidence_id=identifier,
        category=category,
        kind=kind,
        cohort="exact_match",
        label=label or kind,
        statement=f"Verified statement for {identifier}.",
        supporting_posting_count=count,
        denominator=denominator,
        posting_ids=[f"posting-{index}" for index in range(count)],
        confidence=confidence,
        confidence_reasons=["Regression fixture."],
        methodology="Deterministic test fixture.",
        limitations=limitations or [],
        **kwargs,
    )


def salary_catalog(salary_metric):
    return EvidenceCatalog(
        role="Software Engineer",
        location="Texas",
        country_code="us",
        reference_time=datetime.now(UTC),
        coverage="sufficient",
        exact_match_count=20,
        occupational_count=20,
        metrics=[
            metric("count", "demand", "posting_count", count=20, value=20),
            metric("employers", "demand", "employer_count", count=20, value=10),
            metric("recent", "demand", "recent_postings", count=15, value=15),
            metric("disclosure", "compensation", "salary_disclosure", count=20),
            salary_metric,
            metric("python", "skills", "skill_frequency", label="Python", count=12),
        ],
    )


def single_salary_metric():
    return metric(
        "salary-benchmark",
        "compensation",
        "salary_distribution",
        label="Single observed annual salary midpoint",
        count=1,
        confidence="Low",
        currency="USD",
        period="annual",
        value=120000,
        lower_bound=120000,
        upper_bound=120000,
        limitations=[
            "Identical quartile values from a single observation are "
            "mathematically valid descriptive statistics, not a "
            "reliable market salary range.",
            "Additional compensation evidence is required before "
            "publishing a salary band.",
        ],
    )


def test_single_salary_not_presented_as_market_range():
    recommendation = build_compensation_recommendation(
        salary_catalog(single_salary_metric())
    )

    assert recommendation.confidence == "Low"
    assert recommendation.supporting_posting_count == 1
    assert "one data point only" in recommendation.recommendation
    assert "market salary range" in recommendation.recommendation
    assert any(
        "cannot describe a market range" in item for item in recommendation.limitations
    )


def test_single_salary_recommends_more_evidence():
    recommendation = build_compensation_recommendation(
        salary_catalog(single_salary_metric())
    )

    assert "Collect additional compensation evidence" in (recommendation.recommendation)


def test_zero_salaries_never_invent_a_range():
    recommendation = build_compensation_recommendation(
        salary_catalog(
            metric("salary-unavailable", "compensation", "salary_unavailable")
        )
    )

    assert recommendation.confidence == "Low"
    assert recommendation.supporting_posting_count == 0
    assert "Do not establish" in recommendation.recommendation
    assert "unavailable" in recommendation.recommendation


def test_multi_salary_recommendation_states_provenance_limitation():
    recommendation = build_compensation_recommendation(
        salary_catalog(
            metric(
                "salary-benchmark",
                "compensation",
                "salary_distribution",
                count=15,
                confidence="Medium",
                currency="USD",
                period="annual",
                value=120000,
                lower_bound=100000,
                upper_bound=140000,
            )
        )
    )

    assert "100,000.00" in recommendation.recommendation
    assert any(
        "not independently verified" in item for item in recommendation.limitations
    )
    assert any(
        "non-predicted by the data provider" in item
        for item in recommendation.limitations
    )


def make_posting(
    index,
    *,
    salary=None,
    predicted=False,
    employer=None,
):
    return JobPosting(
        posting_id=f"posting-{index:03d}",
        source_id=f"source-{index:03d}",
        title="Senior Data Analyst",
        company=employer or f"Employer {index}",
        location="London",
        country_code="gb",
        description="Analyse datasets and build reports with Python.",
        salary_min=None if salary is None else salary[0],
        salary_max=None if salary is None else salary[1],
        salary_currency=None if salary is None else "gbp",
        salary_period="unknown" if salary is None else "annual",
        salary_is_predicted=None if salary is None else predicted,
        created_at=REFERENCE_TIME - timedelta(days=3),
        retrieved_at=REFERENCE_TIME,
        search_title="data analyst",
        search_attempt=0,
    )


def make_context(postings):
    return AnalyticsContext(
        role="Data Analyst",
        location="London",
        country_code="gb",
        requested_currency="gbp",
        lookback_days=90,
        reference_time=REFERENCE_TIME,
        coverage="sufficient",
        retained_postings=len(postings),
        completed_assessments=len(postings),
        failed_assessments=0,
        pending_assessments=0,
    )


def test_predicted_and_unknown_provenance_salaries_excluded():
    postings = [
        make_posting(0, salary=(50000.0, 70000.0)),
        make_posting(1, salary=(52000.0, 72000.0)),
        # Predicted provider salary.
        make_posting(2, salary=(90000.0, 110000.0), predicted=True),
        # Salary present but provenance unknown.
        make_posting(3, salary=(95000.0, 115000.0), predicted=None),
        # No salary information.
        make_posting(4),
    ]

    market = analyze_market(
        exact_postings=postings,
        occupational_postings=postings,
        context=make_context(postings),
    )

    compensation = market.occupational.compensation

    assert compensation.total_postings == 5
    assert compensation.usable_salary_count == 2

    reasons = {exclusion.reason for exclusion in compensation.exclusions}

    assert "predicted_salary" in reasons
    assert "unknown_salary_provenance" in reasons

    # Disclosure rate uses the full cohort as denominator.
    assert compensation.disclosure_rate == pytest.approx(
        round(100.0 * compensation.disclosed_salary_count / 5, 2)
    )


def test_predicted_salaries_do_not_shift_benchmark():
    disclosed = [(50000.0, 50000.0), (60000.0, 60000.0)]

    postings = [
        make_posting(0, salary=disclosed[0]),
        make_posting(1, salary=disclosed[1]),
        make_posting(2, salary=(500000.0, 500000.0), predicted=True),
    ]

    market = analyze_market(
        exact_postings=postings,
        occupational_postings=postings,
        context=make_context(postings),
    )

    distribution = market.occupational.compensation.distribution

    assert distribution is not None
    assert distribution.sample_size == 2
    assert distribution.median == pytest.approx(55000.0)
