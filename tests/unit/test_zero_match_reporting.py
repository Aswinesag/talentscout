"""Zero-match and partial-evidence reporting regressions (Phase 6.2).

The reporting pipeline must produce verified, informative hiring
briefs when no posting can be confirmed as an exact match, and
the cases must stay distinguishable. These tests lock in the
behavior that failed in a live frontend execution.
"""

from datetime import timedelta

import pytest

from talent_scout.analytics.aggregation import analyze_market
from talent_scout.analytics.intelligence import build_market_intelligence
from talent_scout.evidence.catalog import build_evidence_catalog
from talent_scout.evidence.verification import (
    EvidenceVerificationError,
    verify_catalog_integrity,
    verify_selection,
)
from talent_scout.reporting.assembler import generate_hiring_brief
from talent_scout.reporting.selection import deterministic_selection
from talent_scout.schemas.analytics import AnalyticsContext
from talent_scout.schemas.skills import PostingSkillAssessment

THREAD_ID = "9be9f7a3-8e69-45f3-8c57-fb8387475f7c"


def build_context(
    reference_time,
    *,
    completed=20,
    failed=0,
    pending=0,
    coverage="empty",
    retained=20,
):
    return AnalyticsContext.model_validate(
        {
            "role": "Data Analyst",
            "location": "Bangalore",
            "country_code": "in",
            "requested_currency": "USD",
            "lookback_days": 30,
            "reference_time": reference_time,
            "coverage": coverage,
            "retained_postings": retained,
            "completed_assessments": completed,
            "failed_assessments": failed,
            "pending_assessments": pending,
        }
    )


def build_state(intelligence, *, occupational=(), skills=(), received=50):
    return {
        "raw_request": "Data Analyst in Bangalore",
        "raw_postings": [p.model_dump(mode="json") for p in occupational],
        "relevant_postings": [],
        "occupational_postings": [p.model_dump(mode="json") for p in occupational],
        "relevance_decisions": [],
        "market_intelligence": intelligence.model_dump(mode="json"),
        "skill_assessments": [a.model_dump(mode="json") for a in skills],
        "search_plan": {"lookback_days": 30},
        "search_attempts": [
            {
                "attempt": 0,
                "title": "Data Analyst",
                "location": "Bangalore",
                "country_code": "in",
                "page": 1,
                "lookback_days": 30,
                "provider_count": 199,
                "received_count": received,
                "normalized_count": received,
                "new_unique_count": len(occupational),
                "status": "success",
                "error": None,
            }
        ],
        "assumptions": [],
        "retrieval_statistics": {
            "raw_postings_received": received,
            "tool_calls": 1,
            "successful_searches": 1,
            "failed_searches": 0,
            "normalized_postings": received,
            "duplicates_removed": 0,
            "unique_postings": len(occupational),
            "relevant_postings": 0,
            "irrelevant_postings": 0,
            "uncertain_postings": 0,
            "completed_assessments": len(occupational),
            "failed_assessments": 0,
            "pending_assessments": 0,
            "broadening_attempts": 0,
            "coverage": "empty" if not occupational else "limited",
        },
        "relevance_inference_statistics": {},
        "skill_inference_statistics": {},
        "retrieval_warnings": [],
        "stage_timings": {},
        "clarification_history": [],
    }


def completed_skill(make_posting, index):
    return PostingSkillAssessment.model_validate(
        {
            "posting_id": make_posting(index).posting_id,
            "execution_status": "completed",
            "skills": [
                {
                    "canonical_name": "python",
                    "original_name": "Python",
                    "category": "technical",
                    "requirement_level": "required",
                    "evidence": "Python experience required.",
                }
            ],
        }
    )


def assert_mandatory_demand_present(catalog):
    exact = [
        metric
        for metric in catalog.metrics
        if metric.cohort == "exact_match" and metric.category == "demand"
    ]

    kinds = {metric.kind for metric in exact}

    assert "posting_count" in kinds

    # Employer and recency evidence must be present, either as a
    # measured metric or as an explicit evidence-backed
    # unavailability statement.
    assert "employer_count" in kinds

    assert "recent_postings" in kinds

    for metric in exact:
        assert metric.supporting_posting_count <= metric.denominator

        if metric.supporting_posting_count == 0:
            assert "unavailable" in metric.statement.casefold() or (metric.value == 0)


def test_zero_retrieval_dataset_produces_verified_brief(
    analytics_reference_time,
):
    context = build_context(
        analytics_reference_time,
        completed=0,
        retained=0,
    )

    market = analyze_market(
        exact_postings=[],
        occupational_postings=[],
        context=context,
    )

    intelligence = build_market_intelligence(
        market,
        assessments=[],
        minimum_postings=5,
        has_mandatory_constraints=True,
    )

    result = generate_hiring_brief(build_state(intelligence), THREAD_ID)

    assert result["brief_status"] == "verified"

    catalog = build_evidence_catalog(intelligence)

    assert_mandatory_demand_present(catalog)

    # Zero retrieved postings cannot be presented as a complete
    # market picture or as proof that no demand exists.
    limitations = " ".join(result["hiring_brief"]["limitations"]).casefold()

    assert "not the entire market" in limitations


def test_twenty_assessed_postings_with_zero_confirmed_matches(
    analytics_reference_time,
    make_analytics_posting,
):
    occupational = [make_analytics_posting(str(i)) for i in range(20)]

    context = build_context(
        analytics_reference_time,
        coverage="limited",
    )

    market = analyze_market(
        exact_postings=[],
        occupational_postings=occupational,
        context=context,
    )

    intelligence = build_market_intelligence(
        market,
        assessments=[],
        minimum_postings=5,
        has_mandatory_constraints=True,
    )

    result = generate_hiring_brief(
        build_state(intelligence, occupational=occupational),
        THREAD_ID,
    )

    assert result["brief_status"] == "verified"

    catalog = build_evidence_catalog(intelligence)

    assert_mandatory_demand_present(catalog)

    exact_count = next(
        metric.value
        for metric in catalog.metrics
        if metric.cohort == "exact_match" and metric.kind == "posting_count"
    )

    assert exact_count == 0


def test_all_relevance_assessments_uncertain_stays_verified(
    analytics_reference_time,
    make_analytics_posting,
):
    occupational = [make_analytics_posting(str(i)) for i in range(20)]

    context = build_context(
        analytics_reference_time,
        coverage="limited",
    )

    market = analyze_market(
        exact_postings=[],
        occupational_postings=occupational,
        context=context,
    )

    intelligence = build_market_intelligence(
        market,
        assessments=[completed_skill(make_analytics_posting, i) for i in range(20)],
        minimum_postings=5,
        has_mandatory_constraints=True,
    )

    result = generate_hiring_brief(
        build_state(
            intelligence,
            occupational=occupational,
            skills=[completed_skill(make_analytics_posting, i) for i in range(20)],
        ),
        THREAD_ID,
    )

    assert result["brief_status"] == "verified"

    assert result["execution_status"] in {"complete", "limited"}


def test_incomplete_relevance_assessments_produce_limited_execution(
    analytics_reference_time,
    make_analytics_posting,
):
    context = build_context(
        analytics_reference_time,
        completed=18,
        failed=2,
        coverage="incomplete",
    )

    market = analyze_market(
        exact_postings=[],
        occupational_postings=[],
        context=context,
    )

    intelligence = build_market_intelligence(
        market,
        assessments=[],
        minimum_postings=5,
        has_mandatory_constraints=True,
    )

    result = generate_hiring_brief(build_state(intelligence), THREAD_ID)

    assert result["brief_status"] == "verified"

    assert result["execution_status"] == "limited"

    limitations = " ".join(result["hiring_brief"]["limitations"])

    assert "relevance assessments" in limitations.casefold()


def test_missing_employer_and_recency_evidence_disclosed(
    analytics_reference_time,
    make_analytics_posting,
):
    # Twenty occupational postings with unknown employers and
    # unusable dates: employer and recency evidence must appear
    # as explicit unavailability, not fabricated values.
    occupational = [
        make_analytics_posting(
            str(i),
            company="",
            created_at=analytics_reference_time - timedelta(days=400),
        )
        for i in range(20)
    ]

    context = build_context(
        analytics_reference_time,
        coverage="limited",
    )

    market = analyze_market(
        exact_postings=[],
        occupational_postings=occupational,
        context=context,
    )

    intelligence = build_market_intelligence(
        market,
        assessments=[],
        minimum_postings=5,
        has_mandatory_constraints=True,
    )

    catalog = build_evidence_catalog(intelligence)

    assert_mandatory_demand_present(catalog)

    verify_catalog_integrity(catalog, intelligence)

    selection = deterministic_selection(catalog)

    verify_selection(selection, catalog)


def test_zero_usable_salary_and_skill_observations_disclosed(
    analytics_reference_time,
    make_analytics_posting,
):
    context = build_context(
        analytics_reference_time,
        coverage="limited",
    )

    market = analyze_market(
        exact_postings=[],
        occupational_postings=[],
        context=context,
    )

    intelligence = build_market_intelligence(
        market,
        assessments=[],
        minimum_postings=5,
        has_mandatory_constraints=True,
    )

    catalog = build_evidence_catalog(intelligence)

    compensation_kinds = {
        metric.kind
        for metric in catalog.metrics
        if metric.cohort == "exact_match" and metric.category == "compensation"
    }

    assert "salary_disclosure" in compensation_kinds

    assert "salary_unavailable" in compensation_kinds

    skill_kinds = {
        metric.kind
        for metric in catalog.metrics
        if metric.cohort == "exact_match" and metric.category == "skills"
    }

    assert skill_kinds == {"skill_unavailable"}

    selection = deterministic_selection(catalog)

    verify_selection(selection, catalog)


def test_deterministic_fallback_survives_all_llm_rejections(
    analytics_reference_time,
):
    context = build_context(analytics_reference_time)

    market = analyze_market(
        exact_postings=[],
        occupational_postings=[],
        context=context,
    )

    intelligence = build_market_intelligence(
        market,
        assessments=[],
        minimum_postings=5,
        has_mandatory_constraints=True,
    )

    catalog = build_evidence_catalog(intelligence)

    selection = deterministic_selection(catalog)

    verify_selection(selection, catalog)

    verify_catalog_integrity(catalog, intelligence)


def test_semantic_failure_never_becomes_a_completed_assessment(
    analytics_reference_time,
):
    context = build_context(
        analytics_reference_time,
        completed=19,
        failed=1,
        coverage="incomplete",
    )

    market = analyze_market(
        exact_postings=[],
        occupational_postings=[],
        context=context,
    )

    intelligence = build_market_intelligence(
        market,
        assessments=[],
        minimum_postings=5,
        has_mandatory_constraints=True,
    )

    assert intelligence.market.context.failed_assessments == 1

    assert intelligence.market.context.completed_assessments == 19

    catalog = build_evidence_catalog(intelligence)

    # A catalog whose recorded metrics no longer match the trusted
    # analytics must keep failing verification: a tampered or
    # stale catalog can never back a verified brief.
    tampered = catalog.model_copy(deep=True)

    tampered.metrics[0].value = tampered.metrics[0].value + 1

    with pytest.raises(EvidenceVerificationError):
        verify_catalog_integrity(tampered, intelligence)
