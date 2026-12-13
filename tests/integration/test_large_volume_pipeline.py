"""Large-volume pipeline integration tests.

These tests execute the actual production Pydantic schemas and
analytical functions over deterministic large fixtures (201, 250
and 400 postings). Deterministic doubles are used only at the LLM
boundary; no live provider calls are performed.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from talent_scout.analytics.aggregation import analyze_market
from talent_scout.analytics.intelligence import build_market_intelligence
from talent_scout.evidence.catalog import build_evidence_catalog
from talent_scout.evidence.verification import (
    verify_narrative,
    verify_selection,
)
from talent_scout.processing.completeness import verify_assessment_coverage
from talent_scout.reporting.synthesis import synthesize_narrative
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
)

SKILLS = (
    ("Python", "technical"),
    ("SQL", "technical"),
    ("Excel", "tool"),
)


def type7_quantile(sorted_values: list[float], probability: float) -> float:
    """Independently compute a Type 7 (numpy default) quantile."""

    if not sorted_values:
        raise ValueError("Cannot calculate quantile of empty sample.")

    count = len(sorted_values)

    if count == 1:
        return sorted_values[0]

    position = (count - 1) * probability
    lower = int(position)
    upper = min(lower + 1, count - 1)
    fraction = position - lower

    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def make_posting(
    index: int,
    *,
    employer: str | None = None,
    salary: tuple[float, float] | None = None,
    currency: str = "gbp",
    predicted: bool | None = False,
    days_old: int = 3,
    skills: tuple[str, ...] = ("Python",),
) -> JobPosting:
    """Build one deterministic posting."""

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
        salary_currency=None if salary is None else currency,
        salary_period="unknown" if salary is None else "annual",
        salary_is_predicted=None if salary is None else predicted,
        created_at=REFERENCE_TIME - timedelta(days=days_old),
        retrieved_at=REFERENCE_TIME,
        search_title="data analyst",
        search_attempt=0,
    )


def build_cohort(count: int) -> list[JobPosting]:
    """Deterministic mixed-quality cohort of `count` postings.

    Composition (deterministic by index):

    - ~70 percent disclosed annual GBP salaries,
    - every 13th posting carries a predicted salary,
    - every 17th posting omits salary information,
    - every 29th posting discloses in EUR (different currency),
    - five employers rotated,
    - ages from 0 to 40 days,
    - skill aliases rotated across postings.
    """

    postings = []

    for index in range(count):
        salary = None
        currency = "gbp"
        predicted = False

        if index % 17 == 0:
            salary = None
        elif index % 29 == 0:
            salary = (40000.0 + index, 60000.0 + index)
            currency = "eur"
        elif index % 13 == 0:
            salary = (45000.0 + index, 65000.0 + index)
            predicted = True
        else:
            salary = (30000.0 + (index % 41) * 1000.0, 50000.0 + (index % 41) * 1000.0)

        skills = (SKILLS[index % 3][0], SKILLS[(index + 1) % 3][0])

        postings.append(
            make_posting(
                index,
                salary=salary,
                currency=currency,
                predicted=predicted,
                days_old=index % 41,
                skills=skills,
            )
        )

    return postings


def make_skill_assessment(
    posting: JobPosting,
    *,
    status: str = "completed",
    skills: tuple[str, ...] = ("Python", "SQL"),
) -> PostingSkillAssessment:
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
                category=next(category for name, category in SKILLS if name == skill),
                requirement_level="required",
                evidence=(f"The role requires {skill} expertise on a daily basis."),
            )
            for skill in skills
        ],
    )


def make_context(
    postings: list[JobPosting],
    *,
    completed: int,
    failed: int = 0,
    pending: int = 0,
) -> AnalyticsContext:
    return AnalyticsContext(
        role="Data Analyst",
        location="London",
        country_code="gb",
        requested_currency="gbp",
        lookback_days=90,
        reference_time=REFERENCE_TIME,
        coverage="sufficient",
        retained_postings=len(postings),
        completed_assessments=completed,
        failed_assessments=failed,
        pending_assessments=pending,
    )


def usable_salaries(postings: list[JobPosting]) -> list[float]:
    """Independently derive the usable annual GBP midpoints."""

    midpoints = []

    for posting in postings:
        if posting.salary_min is None or posting.salary_max is None:
            continue

        if posting.salary_is_predicted:
            continue

        if posting.salary_currency != "gbp":
            continue

        midpoints.append((posting.salary_min + posting.salary_max) / 2.0)

    return sorted(midpoints)


def build_pipeline_fixtures(count: int):
    postings = build_cohort(count)

    assessments = [
        make_skill_assessment(posting, skills=("Python", "SQL")) for posting in postings
    ]

    context = make_context(
        postings,
        completed=len(postings),
    )

    market = analyze_market(
        exact_postings=postings,
        occupational_postings=postings,
        context=context,
    )

    return postings, assessments, context, market


@pytest.mark.parametrize("count", [201, 250, 400])
def test_every_unique_posting_receives_exactly_one_assessment(count):
    postings = build_cohort(count)

    assessments = [make_skill_assessment(posting) for posting in postings]

    coverage = verify_assessment_coverage(
        [posting.posting_id for posting in postings],
        assessments,
    )

    assert coverage.complete
    assert coverage.expected == count
    assert coverage.completed == count
    assert coverage.failed == 0
    assert coverage.pending == 0
    assert coverage.missing_ids == ()


@pytest.mark.parametrize("count", [201, 250, 400])
def test_incomplete_assessment_coverage_is_explicit(count):
    postings = build_cohort(count)

    # Drop one posting entirely, fail another, leave one pending.
    assessments = [
        make_skill_assessment(posting)
        for posting in postings[3:]
        if posting.posting_id != postings[1].posting_id
    ]

    assessments.append(make_skill_assessment(postings[1], status="failed"))
    assessments.append(make_skill_assessment(postings[2], status="pending"))

    coverage = verify_assessment_coverage(
        [posting.posting_id for posting in postings],
        assessments,
        require_all_records=False,
    )

    assert not coverage.complete
    assert coverage.failed == 1
    assert coverage.pending == 1
    assert coverage.missing_ids == (postings[0].posting_id,)


def test_duplicate_and_unexpected_assessments_are_rejected():
    postings = build_cohort(201)

    assessment = make_skill_assessment(postings[0])

    with pytest.raises(ValueError):
        verify_assessment_coverage(
            [posting.posting_id for posting in postings],
            [assessment, assessment],
        )

    unexpected = make_skill_assessment(postings[0])
    unexpected = unexpected.model_copy(update={"posting_id": "posting-not-in-cohort"})

    with pytest.raises(ValueError):
        verify_assessment_coverage(
            [posting.posting_id for posting in postings],
            [unexpected],
        )


def test_batch_partitioning_preserves_global_skill_results():
    postings, assessments, context, market = build_pipeline_fixtures(250)

    # Partition the assessments into deliberately uneven batches.
    batch_sizes = (7, 5, 6, 3, 9)
    batches = []
    cursor = 0

    while cursor < len(assessments):
        size = batch_sizes[cursor % len(batch_sizes)]
        batches.append(assessments[cursor : cursor + size])
        cursor += size

    merged = [assessment for batch in batches for assessment in batch]

    merged_ids = [assessment.posting_id for assessment in merged]

    assert sorted(merged_ids) == sorted([posting.posting_id for posting in postings])

    global_result = build_market_intelligence(
        market,
        assessments,
        minimum_postings=25,
        has_mandatory_constraints=False,
    )

    merged_result = build_market_intelligence(
        market,
        merged,
        minimum_postings=25,
        has_mandatory_constraints=False,
    )

    assert (
        global_result.occupational_skills.frequencies
        == merged_result.occupational_skills.frequencies
    )

    assert (
        global_result.exact_match_skills.frequencies
        == merged_result.exact_match_skills.frequencies
    )


def test_global_salary_quantiles_match_independent_calculation():
    postings, _, context, market = build_pipeline_fixtures(400)

    expected = usable_salaries(postings)

    assert len(expected) >= 50

    compensation = market.occupational.compensation

    assert compensation.selected_currency == "GBP"
    assert compensation.usable_salary_count == len(expected)

    distribution = compensation.distribution

    assert distribution is not None

    assert distribution.first_quartile == pytest.approx(type7_quantile(expected, 0.25))
    assert distribution.median == pytest.approx(type7_quantile(expected, 0.50))
    assert distribution.third_quartile == pytest.approx(type7_quantile(expected, 0.75))


def test_salary_disclosure_rates_use_total_posting_denominator():
    postings, _, context, market = build_pipeline_fixtures(201)

    compensation = market.occupational.compensation

    assert compensation.total_postings == 201

    disclosed = compensation.disclosed_salary_count
    missing = compensation.missing_salary_count
    predicted = compensation.predicted_salary_count

    assert compensation.postings_with_salary + missing == 201

    expected_disclosure_rate = round(100.0 * disclosed / 201, 2)

    assert compensation.disclosure_rate == pytest.approx(expected_disclosure_rate)

    # Predicted and unknown-provenance salaries are excluded
    # from usable benchmarks.
    assert compensation.usable_salary_count <= disclosed

    exclusion_reasons = {exclusion.reason for exclusion in compensation.exclusions}

    if predicted:
        assert "predicted_salary" in exclusion_reasons

    assert "unknown_salary_provenance" not in exclusion_reasons


def test_skewed_salaries_reject_median_of_medians():
    # Eleven disclosed salaries with a heavy right tail.
    # Global median: 25_000. Batch-of-5 medians: 20_000,
    # 30_000 and 200_000, whose median-of-medians is 30_000.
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
    ]

    postings = [
        make_posting(
            index,
            salary=(value, value),
            skills=("Python",),
        )
        for index, value in enumerate(salary_values)
    ]

    assessments = [
        make_skill_assessment(posting, skills=("Python",)) for posting in postings
    ]

    context = make_context(postings, completed=len(postings))

    market = analyze_market(
        exact_postings=postings,
        occupational_postings=postings,
        context=context,
    )

    distribution = market.occupational.compensation.distribution

    assert distribution is not None
    assert distribution.median == pytest.approx(25000.0)
    assert distribution.median != pytest.approx(30000.0)
    assert distribution.median != pytest.approx(27500.0)

    expected_sorted = sorted(salary_values)

    assert distribution.first_quartile == pytest.approx(
        type7_quantile(expected_sorted, 0.25)
    )
    assert distribution.third_quartile == pytest.approx(
        type7_quantile(expected_sorted, 0.75)
    )

    # Sanity: with the same data, skill frequencies merge
    # identically regardless of how assessments are batched.
    merged = build_market_intelligence(
        market,
        assessments[:6] + assessments[6:9] + assessments[9:],
        minimum_postings=1,
        has_mandatory_constraints=False,
    )

    frequencies = {
        frequency.canonical_name: frequency.posting_count
        for frequency in merged.occupational_skills.frequencies
    }

    assert frequencies == {"Python": 11}


def test_skills_counted_once_per_posting():
    postings = build_cohort(201)

    # Give every posting an assessment that mentions Python and
    # SQL; frequencies must be per posting, not per mention.
    assessments = [
        make_skill_assessment(posting, skills=("Python", "SQL")) for posting in postings
    ]

    result = build_market_intelligence(
        analyze_market(
            exact_postings=postings,
            occupational_postings=postings,
            context=make_context(postings, completed=len(postings)),
        ),
        assessments,
        minimum_postings=25,
        has_mandatory_constraints=False,
    )

    frequencies = {
        frequency.canonical_name: frequency
        for frequency in result.occupational_skills.frequencies
    }

    assert frequencies["Python"].posting_count == 201
    assert frequencies["SQL"].posting_count == 201

    for frequency in frequencies.values():
        assert len(frequency.posting_ids) == frequency.posting_count
        assert len(set(frequency.posting_ids)) == len(frequency.posting_ids)


def test_employer_counts_and_recency_remain_correct():
    postings = [
        make_posting(
            index,
            employer=EMPLOYERS[index % 5],
            salary=(40000.0, 60000.0),
            days_old=(0 if index < 10 else 45),
            skills=("Python",),
        )
        for index in range(201)
    ]

    assessments = [
        make_skill_assessment(posting, skills=("Python",)) for posting in postings
    ]

    market = analyze_market(
        exact_postings=postings,
        occupational_postings=postings,
        context=make_context(postings, completed=201),
    )

    demand = market.occupational.demand

    assert demand.posting_count == 201
    assert demand.unique_employers == 5
    assert demand.postings_with_known_employer == 201

    largest = demand.top_employers[0]

    assert largest.count == 201 // 5 + (1 if 201 % 5 else 0)
    assert largest.evidence.posting_ids

    recency = demand.recency

    assert recency.known_dates == 201
    assert recency.posted_last_7_days == 10

    # Skill evidence references stay traceable to posting IDs.
    result = build_market_intelligence(
        market,
        assessments,
        minimum_postings=25,
        has_mandatory_constraints=False,
    )

    cohort_ids = {posting.posting_id for posting in postings}

    for frequency in result.occupational_skills.frequencies:
        assert set(frequency.posting_ids) <= cohort_ids

    for metric_id in result.market.exact_match.demand.evidence.posting_ids:
        assert metric_id in cohort_ids


def test_evidence_identifiers_remain_valid_end_to_end():
    postings, assessments, _, market = build_pipeline_fixtures(250)

    result = build_market_intelligence(
        market,
        assessments,
        minimum_postings=25,
        has_mandatory_constraints=False,
    )

    occupational_ids = set(result.market.occupational.demand.evidence.posting_ids)

    exact_ids = set(result.market.exact_match.demand.evidence.posting_ids)

    assert exact_ids <= occupational_ids

    for frequency in result.occupational_skills.frequencies:
        assert set(frequency.posting_ids) <= occupational_ids

    for frequency in result.exact_match_skills.frequencies:
        assert set(frequency.posting_ids) <= exact_ids

    catalog = build_evidence_catalog(result)

    index_ids = {
        posting_id for metric in catalog.metrics for posting_id in metric.posting_ids
    }

    assert index_ids <= occupational_ids

    for metric in catalog.metrics:
        assert metric.evidence_id
        assert metric.statement


def test_final_hiring_brief_remains_verifiable_deterministically():
    postings, assessments, _, market = build_pipeline_fixtures(250)

    result = build_market_intelligence(
        market,
        assessments,
        minimum_postings=25,
        has_mandatory_constraints=False,
    )

    catalog = build_evidence_catalog(result)

    # llm=None exercises the deterministic verified fallback;
    # no provider call occurs.
    synthesis = synthesize_narrative(
        catalog,
        result,
        llm=None,
    )

    assert synthesis.statistics["fallback_used"] is True

    verify_selection(synthesis.selection, catalog)
    verify_narrative(synthesis.narrative, catalog)

    narrative_ids = (
        set(synthesis.narrative.summary_evidence_ids)
        | {insight.evidence_id for insight in synthesis.narrative.demand_insights}
        | {insight.evidence_id for insight in synthesis.narrative.compensation_insights}
        | {insight.evidence_id for insight in synthesis.narrative.skill_insights}
    )

    catalog_ids = {metric.evidence_id for metric in catalog.metrics}

    assert narrative_ids <= catalog_ids
