"""Final backend acceptance integration tests (Phase 5F/F2).

Offline acceptance scenarios over production schemas and
analytical functions. Deterministic doubles are used only at
the LLM boundary (``llm=None`` exercises the verified
deterministic fallback); no live provider calls are performed.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Literal

import pytest
from pydantic import BaseModel

from talent_scout.analytics.aggregation import analyze_market
from talent_scout.analytics.intelligence import build_market_intelligence
from talent_scout.evidence.catalog import build_evidence_catalog
from talent_scout.processing.completeness import verify_assessment_coverage
from talent_scout.processing.durable_assessments import DurableAssessmentStore
from talent_scout.reporting.assembler import (
    determine_execution_status,
    generate_hiring_brief,
)
from talent_scout.schemas.analytics import AnalyticsContext
from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.skills import (
    PostingSkillAssessment,
    VerifiedSkill,
)

REFERENCE_TIME = datetime(2025, 6, 1, 12, 0, 0, tzinfo=UTC)

EMPLOYERS = (
    "Acme Analytics",
    "DataWorks Ltd",
    "Insight Partners",
    "Brighton Labs",
    "Corvus Data",
    "Halcyon Systems",
    "Meridian Group",
    "Northgate Tech",
)


def type7_quantile(sorted_values: list[float], probability: float) -> float:
    count = len(sorted_values)

    if count == 1:
        return sorted_values[0]

    position = (count - 1) * probability
    lower = int(position)
    upper = min(lower + 1, count - 1)
    fraction = position - lower

    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def make_posting(
    index,
    *,
    employer=None,
    salary=None,
    predicted=False,
    days_old=3,
    skills=("Python",),
):
    skill_sentences = " ".join(
        f"The role requires {skill} expertise on a daily basis." for skill in skills
    )

    return JobPosting(
        posting_id=f"posting-{index:05d}",
        source_id=f"source-{index:05d}",
        title="Senior Data Analyst",
        company=employer or EMPLOYERS[index % len(EMPLOYERS)],
        location="London",
        country_code="gb",
        description=("Analyse datasets and build reports. " + skill_sentences),
        salary_min=None if salary is None else salary[0],
        salary_max=None if salary is None else salary[1],
        salary_currency=None if salary is None else "gbp",
        salary_period="unknown" if salary is None else "annual",
        salary_is_predicted=None if salary is None else predicted,
        created_at=REFERENCE_TIME - timedelta(days=days_old),
        retrieved_at=REFERENCE_TIME,
        search_title="data analyst",
        search_attempt=0,
    )


def make_skill_assessment(
    posting,
    *,
    status="completed",
    skills=("Python", "SQL"),
):
    if status != "completed":
        return PostingSkillAssessment(
            posting_id=posting.posting_id,
            execution_status=status,
            failure_reason=(None if status == "pending" else "provider_timeout"),
        )

    return PostingSkillAssessment(
        posting_id=posting.posting_id,
        execution_status="completed",
        skills=[
            VerifiedSkill(
                canonical_name=skill,
                original_name=skill,
                category="technical",
                requirement_level="required",
                evidence=(f"The role requires {skill} expertise on a daily basis."),
            )
            for skill in skills
        ],
    )


def make_context(postings, *, completed=None, failed=0, pending=0):
    return AnalyticsContext(
        role="Data Analyst",
        location="London",
        country_code="gb",
        requested_currency="gbp",
        lookback_days=90,
        reference_time=REFERENCE_TIME,
        coverage="sufficient",
        retained_postings=len(postings),
        completed_assessments=(len(postings) if completed is None else completed),
        failed_assessments=failed,
        pending_assessments=pending,
    )


def build_market(
    postings,
    *,
    assessments=None,
    failed=0,
    pending=0,
    minimum_postings=10,
    has_mandatory_constraints=False,
):
    if assessments is None:
        assessments = [make_skill_assessment(posting) for posting in postings]

    market = analyze_market(
        exact_postings=postings,
        occupational_postings=postings,
        context=make_context(
            postings,
            completed=len(postings) - failed - pending,
            failed=failed,
            pending=pending,
        ),
    )

    intelligence = build_market_intelligence(
        market,
        assessments,
        minimum_postings=minimum_postings,
        has_mandatory_constraints=has_mandatory_constraints,
    )

    return intelligence, assessments


def make_state(intelligence, *, raw_count=120, clarifications=None):
    return {
        "raw_request": "Data Analyst in London",
        "retrieval_statistics": {"raw_postings_received": raw_count},
        "search_plan": {"lookback_days": 30},
        "search_attempts": [],
        "clarification_history": clarifications or [],
        "market_intelligence": intelligence,
    }


# ---------------------------------------------------------------------------
# Scenario 1: clear request, complete execution
# ---------------------------------------------------------------------------


def test_clear_request_complete_execution():
    postings = [
        make_posting(
            index,
            salary=(40000.0 + (index % 10) * 1000.0, 60000.0 + (index % 10) * 1000.0),
            days_old=index % 20,
        )
        for index in range(60)
    ]

    intelligence, _ = build_market(postings)

    result = generate_hiring_brief(
        make_state(intelligence),
        "e3dbd28b-036c-4e41-95ed-9d1ed64ffc99",
        llm=None,
    )

    assert result["brief_status"] == "verified"
    assert result["execution_status"] == "complete"

    coverage = verify_assessment_coverage(
        [posting.posting_id for posting in postings],
        [make_skill_assessment(posting) for posting in postings],
    )

    assert coverage.complete


# ---------------------------------------------------------------------------
# Scenario 2: incomplete skill extraction is limited, not invalid
# ---------------------------------------------------------------------------


def test_incomplete_skill_extraction_is_limited_execution():
    postings = [
        make_posting(
            index,
            salary=(40000.0 + index * 500.0, 60000.0 + index * 500.0),
            days_old=index % 20,
        )
        for index in range(40)
    ]

    assessments = [make_skill_assessment(posting) for posting in postings]

    assessments[5] = make_skill_assessment(postings[5], status="failed")
    assessments[9] = make_skill_assessment(postings[9], status="pending")

    intelligence, _ = build_market(
        postings,
        assessments=assessments,
        failed=0,
        pending=0,
    )

    coverage = verify_assessment_coverage(
        [posting.posting_id for posting in postings],
        assessments,
    )

    assert not coverage.complete
    assert coverage.failed == 1
    assert coverage.pending == 1

    assert determine_execution_status(intelligence) == "limited"

    result = generate_hiring_brief(
        make_state(intelligence),
        "e3dbd28b-036c-4e41-95ed-9d1ed64ffc99",
        llm=None,
    )

    # A verified brief with incomplete skill extraction is
    # classified as limited execution, not complete execution.
    assert result["brief_status"] == "verified"
    assert result["execution_status"] == "limited"

    limitations = " ".join(result["hiring_brief"]["limitations"])

    assert "incomplete" in limitations.casefold()


# ---------------------------------------------------------------------------
# Scenario 3: provider rate-limit degradation is visible
# ---------------------------------------------------------------------------


def test_rate_limit_degradation_produces_limited_execution():
    postings = [
        make_posting(
            index,
            salary=(40000.0 + index * 500.0, 60000.0 + index * 500.0),
            days_old=index % 20,
        )
        for index in range(40)
    ]

    intelligence, _ = build_market(postings)

    controller = SimpleNamespace(rate_limit_events=1)

    assert determine_execution_status(intelligence, controller=controller) == (
        "limited"
    )

    result = generate_hiring_brief(
        make_state(intelligence),
        "e3dbd28b-036c-4e41-95ed-9d1ed64ffc99",
        llm=None,
        controller=controller,
    )

    assert result["execution_status"] == "limited"

    notes = " ".join(result["hiring_brief"]["limitations"])

    assert "rate-limit" in notes.casefold()


# ---------------------------------------------------------------------------
# Scenarios 4-6: salary observation sizes
# ---------------------------------------------------------------------------


def test_zero_usable_salaries_state_unavailability_explicitly():
    postings = [make_posting(index, skills=("Python",)) for index in range(30)]

    intelligence, _ = build_market(postings)

    compensation = intelligence.market.occupational.compensation

    assert compensation.distribution is None
    assert compensation.usable_salary_count == 0

    catalog = build_evidence_catalog(intelligence)

    unavailable = [
        metric for metric in catalog.metrics if metric.kind == "salary_unavailable"
    ]

    assert unavailable
    assert "unavailable" in unavailable[0].statement.casefold()

    result = generate_hiring_brief(
        make_state(intelligence),
        "e3dbd28b-036c-4e41-95ed-9d1ed64ffc99",
        llm=None,
    )

    recommendation = next(
        item
        for item in result["hiring_brief"]["recommendations"]
        if item["recommendation_type"] == "compensation"
    )

    assert "Do not establish" in recommendation["recommendation"]


def test_single_usable_salary_is_one_observation_not_a_range():
    postings = [
        make_posting(0, salary=(50000.0, 50000.0), skills=("Python",)),
        *(make_posting(index, skills=("Python",)) for index in range(1, 30)),
    ]

    intelligence, _ = build_market(postings)

    distribution = intelligence.market.occupational.compensation.distribution

    assert distribution is not None
    assert distribution.sample_size == 1
    assert distribution.median == pytest.approx(50000.0)
    assert distribution.first_quartile == pytest.approx(50000.0)
    assert distribution.third_quartile == pytest.approx(50000.0)

    catalog = build_evidence_catalog(intelligence)

    benchmark = next(
        metric for metric in catalog.metrics if metric.kind == "salary_distribution"
    )

    assert benchmark.supporting_posting_count == 1
    assert "single observed advertisement" in benchmark.statement.casefold()

    result = generate_hiring_brief(
        make_state(intelligence),
        "e3dbd28b-036c-4e41-95ed-9d1ed64ffc99",
        llm=None,
    )

    recommendation = next(
        item
        for item in result["hiring_brief"]["recommendations"]
        if item["recommendation_type"] == "compensation"
    )

    assert "one data point only" in recommendation["recommendation"]


def test_multiple_salaries_match_independent_quantiles():
    # Deliberately skewed sample that rejects median-of-medians.
    salary_values = [
        20000.0,
        20000.0,
        20000.0,
        25000.0,
        25000.0,
        25000.0,
        30000.0,
        30000.0,
        30000.0,
        200000.0,
        200000.0,
        40000.0,
        42000.0,
        44000.0,
    ]

    postings = [
        make_posting(index, salary=(value, value), skills=("Python",))
        for index, value in enumerate(salary_values)
    ]

    intelligence, _ = build_market(postings)

    distribution = intelligence.market.occupational.compensation.distribution

    expected = sorted(salary_values)

    assert distribution.median == pytest.approx(type7_quantile(expected, 0.50))
    assert distribution.first_quartile == pytest.approx(type7_quantile(expected, 0.25))
    assert distribution.third_quartile == pytest.approx(type7_quantile(expected, 0.75))

    assert distribution.median == pytest.approx(30000.0)
    assert distribution.median != pytest.approx(40000.0)


# ---------------------------------------------------------------------------
# Scenario 7: all three outlook classifications reachable
# ---------------------------------------------------------------------------


def test_favourable_outlook_reachable_from_pipeline():
    postings = [
        make_posting(
            index,
            salary=(40000.0, 60000.0),
            days_old=(2 if index < 14 else 45),
        )
        for index in range(40)
    ]

    intelligence, _ = build_market(postings)

    assert intelligence.outlook.outlook == "Favourable"


def test_competitive_outlook_reachable_from_pipeline():
    postings = [
        make_posting(
            index,
            salary=(40000.0, 60000.0),
            days_old=2,
        )
        for index in range(40)
    ]

    intelligence, _ = build_market(postings)

    assert intelligence.outlook.outlook == "Competitive"
    assert intelligence.outlook.confidence in {"Medium", "High"}


def test_hard_to_fill_outlook_reachable_from_pipeline():
    occupational = [
        make_posting(
            index,
            salary=(40000.0, 60000.0),
            days_old=index % 20,
        )
        for index in range(50)
    ]

    exact = occupational[:10]

    assessments = [make_skill_assessment(posting) for posting in occupational]

    market = analyze_market(
        exact_postings=exact,
        occupational_postings=occupational,
        context=make_context(occupational),
    )

    intelligence = build_market_intelligence(
        market,
        assessments,
        minimum_postings=10,
        has_mandatory_constraints=True,
    )

    assert intelligence.outlook.outlook == "Hard to fill"


# ---------------------------------------------------------------------------
# Scenario 8: ambiguous request with recorded clarification
# ---------------------------------------------------------------------------


def test_clarified_request_recorded_in_run_notes():
    postings = [
        make_posting(
            index,
            salary=(40000.0 + index * 500.0, 60000.0 + index * 500.0),
            days_old=index % 20,
        )
        for index in range(40)
    ]

    intelligence, _ = build_market(postings)

    state = make_state(
        intelligence,
        clarifications=[
            {
                "questions": ["Which seniority level should the search target?"],
                "answers": ["Senior only."],
            }
        ],
    )

    result = generate_hiring_brief(
        state,
        "e3dbd28b-036c-4e41-95ed-9d1ed64ffc99",
        llm=None,
    )

    clarifications = result["hiring_brief"]["run_notes"]["clarifications"]

    assert clarifications[0]["answer"] == "Senior only."
    assert result["brief_status"] == "verified"


# ---------------------------------------------------------------------------
# Scenario 9: large-volume acceptance
# ---------------------------------------------------------------------------


def large_volume_postings(count):
    return [
        make_posting(
            index,
            salary=(30000.0 + (index % 41) * 1000.0, 50000.0 + (index % 41) * 1000.0),
            days_old=index % 41,
            skills=("Python", "SQL"),
        )
        for index in range(count)
    ]


@pytest.mark.parametrize("count", [201, 250, 400])
def test_large_volume_assessment_coverage(count):
    postings = large_volume_postings(count)

    assessments = [make_skill_assessment(posting) for posting in postings]

    coverage = verify_assessment_coverage(
        [posting.posting_id for posting in postings],
        assessments,
    )

    assert coverage.complete
    assert coverage.completed == count


def test_large_volume_201_full_brief_verified():
    postings = large_volume_postings(201)

    intelligence, _ = build_market(postings, minimum_postings=25)

    result = generate_hiring_brief(
        make_state(intelligence, raw_count=310),
        "e3dbd28b-036c-4e41-95ed-9d1ed64ffc99",
        llm=None,
    )

    assert result["brief_status"] == "verified"
    assert result["execution_status"] == "complete"

    notes = result["hiring_brief"]["run_notes"]

    assert notes["retained_postings"] == 201
    assert notes["raw_postings_received"] == 310


# ---------------------------------------------------------------------------
# Scenario 10: generated artifacts contain no secrets
# ---------------------------------------------------------------------------


def test_generated_artifacts_contain_no_secrets():
    postings = [
        make_posting(
            index,
            salary=(40000.0 + index * 500.0, 60000.0 + index * 500.0),
            days_old=index % 20,
        )
        for index in range(40)
    ]

    intelligence, _ = build_market(postings)

    result = generate_hiring_brief(
        make_state(intelligence),
        "e3dbd28b-036c-4e41-95ed-9d1ed64ffc99",
        llm=None,
    )

    serialized = json.dumps(result, default=str).casefold()

    for fragment in ("api_key", "apikey", "authorization", "bearer", "gsk_", "secret"):
        assert fragment not in serialized


# ---------------------------------------------------------------------------
# Scenario 11: recovery accounting remains bounded
# ---------------------------------------------------------------------------


class Assessment(BaseModel):
    posting_id: str

    execution_status: Literal[
        "completed",
        "failed",
        "pending",
    ]


def test_recovery_accounting_remains_bounded(tmp_path):
    payloads = {f"posting-{index:03d}": {"title": "Data Analyst"} for index in range(3)}

    def create_store():
        return DurableAssessmentStore(
            tmp_path / "checkpoint.json",
            Assessment,
            task="skills",
            policy_version="5.1",
            model_name="test-model",
            prompt="Assess postings.",
            request_context={"role": "Data Analyst"},
            posting_payloads=payloads,
        )

    store = create_store()

    store.reserve_call(max_calls=3)
    store.reserve_call(max_calls=3)

    restored = create_store()
    restored.restore()

    assert restored.calls_reserved == 2

    with pytest.raises(RuntimeError):
        restored.reserve_call(max_calls=2)
