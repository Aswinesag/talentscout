"""Shared fixtures for UI workspace tests.

The report fixture is built with the real backend Pydantic
schemas and dumped to the artifact dict shape, so UI tests
exercise the same validation path as production data.
"""

from datetime import UTC, datetime

import pytest

from talent_scout.schemas.brief import (
    BriefInsight,
    BriefNarrative,
    BriefOutlook,
    BriefRunNotes,
    EvidenceCatalog,
    EvidenceMetric,
    HiringBrief,
    HiringRecommendation,
)

REFERENCE_TIME = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)

POSTING_IDS = [f"adzuna:us:{index}" for index in range(100, 106)]


def _fixture_postings():
    """Six postings matching POSTING_IDS, built with the real schema."""

    from datetime import timedelta

    from talent_scout.schemas.posting import JobPosting

    postings = []

    for index, posting_id in enumerate(POSTING_IDS):
        postings.append(
            JobPosting.model_validate(
                {
                    "posting_id": posting_id,
                    "source_id": str(100 + index),
                    "title": "Backend Developer",
                    "company": f"Employer {index % 3}",
                    "location": "Austin, Texas",
                    "country_code": "us",
                    "description": ("Backend development using Python and SQL."),
                    "contract_time": "full_time",
                    "salary_min": 60000.0,
                    "salary_max": 80000.0,
                    "salary_currency": "USD",
                    "salary_period": "annual",
                    "salary_is_predicted": False,
                    "created_at": (REFERENCE_TIME - timedelta(days=2)),
                    "retrieved_at": REFERENCE_TIME,
                    "search_title": "Backend Developer",
                    "search_attempt": 0,
                }
            )
        )

    return postings


def _fixture_intelligence():
    """Real market intelligence for the fixture cohort.

    Built with the production analytics builders so the fixture
    carries the same validated market intelligence record the
    reporting node emits for a verified brief.
    """

    from talent_scout.analytics.aggregation import analyze_market
    from talent_scout.analytics.intelligence import build_market_intelligence
    from talent_scout.schemas.analytics import AnalyticsContext
    from talent_scout.schemas.skills import PostingSkillAssessment

    postings = _fixture_postings()

    context = AnalyticsContext.model_validate(
        {
            "role": "Backend Developer",
            "location": "Austin, Texas",
            "country_code": "us",
            "requested_currency": "USD",
            "lookback_days": 30,
            "reference_time": REFERENCE_TIME,
            "coverage": "sufficient",
            "retained_postings": len(postings),
            "completed_assessments": len(postings),
            "failed_assessments": 0,
            "pending_assessments": 0,
        }
    )

    market = analyze_market(
        exact_postings=postings,
        occupational_postings=postings,
        context=context,
    )

    assessments = [
        PostingSkillAssessment.model_validate(
            {
                "posting_id": posting.posting_id,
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
        for posting in postings
    ]

    return build_market_intelligence(
        market,
        assessments=assessments,
        minimum_postings=5,
        has_mandatory_constraints=True,
    )


def _metric(
    evidence_id,
    category,
    kind,
    *,
    cohort="exact_match",
    label,
    statement,
    value=None,
    percentage=None,
    currency=None,
    lower_bound=None,
    upper_bound=None,
    period=None,
    count=None,
    denominator=6,
):
    count = count if count is not None else denominator

    return EvidenceMetric(
        evidence_id=evidence_id,
        category=category,
        kind=kind,
        cohort=cohort,
        label=label,
        statement=statement,
        value=value,
        percentage=percentage,
        currency=currency,
        period=period,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        supporting_posting_count=count,
        denominator=denominator,
        posting_ids=list(POSTING_IDS[:count]),
        confidence="Medium",
        confidence_reasons=["Test fixture."],
        methodology="Fixture methodology.",
        limitations=["Fixture limitation."],
    )


def _insight(metric):
    return BriefInsight(
        insight_id=metric.evidence_id,
        category=metric.category,
        cohort=metric.cohort,
        statement=metric.statement,
        confidence=metric.confidence,
        supporting_posting_count=metric.supporting_posting_count,
        denominator=metric.denominator,
        evidence_id=metric.evidence_id,
        posting_ids=list(metric.posting_ids),
        limitations=list(metric.limitations),
    )


@pytest.fixture
def make_ui_report():
    """Factory building a verified report payload dict.

    Overrides allow tests to vary salary availability, skill
    coverage, execution status and verification state.
    """

    def factory(
        *,
        salary_mode="distribution",
        skill_mode="available",
        execution_status="complete",
        brief_status="verified",
        verification=None,
    ):
        if salary_mode == "distribution":
            salary_metrics = [
                _metric(
                    "exact_match.compensation.disclosure",
                    "compensation",
                    "salary_disclosure",
                    label="Salary disclosure rate",
                    statement="2 of 6 postings disclosed usable salaries.",
                    value=2,
                    percentage=33.33,
                    count=2,
                ),
                _metric(
                    "exact_match.compensation.distribution",
                    "compensation",
                    "salary_distribution",
                    label="Annual salary distribution",
                    statement=(
                        "Median annual advertised salary midpoint is USD 70,000."
                    ),
                    value=70000.0,
                    currency="USD",
                    period="annual",
                    lower_bound=65000.0,
                    upper_bound=75000.0,
                    count=2,
                ),
            ]

        elif salary_mode == "single":
            salary_metrics = [
                _metric(
                    "exact_match.compensation.disclosure",
                    "compensation",
                    "salary_disclosure",
                    label="Salary disclosure rate",
                    statement="1 of 6 postings disclosed a usable salary.",
                    value=1,
                    percentage=16.67,
                    count=1,
                ),
                _metric(
                    "exact_match.compensation.distribution",
                    "compensation",
                    "salary_distribution",
                    label="Single observed salary",
                    statement=("One observed annual salary midpoint of USD 90,000."),
                    value=90000.0,
                    currency="USD",
                    period="annual",
                    lower_bound=90000.0,
                    upper_bound=90000.0,
                    count=1,
                ),
            ]

        else:
            salary_metrics = [
                _metric(
                    "exact_match.compensation.unavailable",
                    "compensation",
                    "salary_unavailable",
                    label="Salary benchmark unavailable",
                    statement=(
                        "No defensible numerical salary benchmark is "
                        "available for this sample."
                    ),
                    count=0,
                    denominator=6,
                ),
            ]

        if skill_mode == "available":
            skill_metrics = [
                _metric(
                    "exact_match.skills.python",
                    "skills",
                    "skill_frequency",
                    label="Python",
                    statement="Python was observed in 4 of 6 postings.",
                    value=4,
                    percentage=66.67,
                    count=4,
                ),
            ]

        else:
            skill_metrics = [
                _metric(
                    "exact_match.skills.unavailable",
                    "skills",
                    "skill_unavailable",
                    label="Skill evidence unavailable",
                    statement=("No verified skill evidence is available for this run."),
                    count=0,
                    denominator=6,
                ),
            ]

        metrics = [
            _metric(
                "exact_match.demand.count",
                "demand",
                "posting_count",
                label="Confirmed posting count",
                statement="The exact-match sample contains 6 postings.",
                value=6,
            ),
            _metric(
                "exact_match.demand.employers",
                "demand",
                "employer_count",
                label="Distinct employers",
                statement="The sample contains 3 distinct employers.",
                value=3,
            ),
            _metric(
                "exact_match.demand.employer.acme",
                "demand",
                "employer_frequency",
                label="Acme Corp",
                statement="Acme Corp posted 3 of 6 postings.",
                value=3,
                percentage=50.0,
                count=3,
            ),
            _metric(
                "exact_match.demand.title.backend",
                "demand",
                "title_frequency",
                label="Backend Developer",
                statement="Backend Developer appeared in 5 of 6 postings.",
                value=5,
                percentage=83.33,
                count=5,
            ),
            _metric(
                "exact_match.demand.recent",
                "demand",
                "recent_postings",
                label="Posted within 7 days",
                statement="4 of 6 postings were published within 7 days.",
                value=4,
                count=4,
            ),
            *salary_metrics,
            *skill_metrics,
        ]

        catalog = EvidenceCatalog(
            role="Backend Developer",
            location="Austin, Texas",
            country_code="us",
            reference_time=REFERENCE_TIME,
            coverage="sufficient",
            exact_match_count=6,
            occupational_count=6,
            metrics=metrics,
            limitations=["Fixture catalog limitation."],
        )

        narrative = BriefNarrative(
            executive_summary=[
                "The exact-match sample contains 6 confirmed job postings.",
                "The sample contains 3 distinct employers.",
            ],
            summary_evidence_ids=[
                "exact_match.demand.count",
                "exact_match.demand.employers",
            ],
            demand_insights=[_insight(metrics[0])],
            compensation_insights=[
                _insight(salary_metrics[0]),
            ],
            skill_insights=[_insight(skill_metrics[0])],
            synthesis_method="llm_verified",
        )

        recommendation = HiringRecommendation(
            recommendation_type="title",
            recommendation="Retain Backend Developer as the hiring title.",
            rationale="The title distribution supports the requested title.",
            confidence="Medium",
            supporting_posting_count=6,
            evidence_ids=["exact_match.demand.title.backend"],
            limitations=["Fixture recommendation limitation."],
        )

        recommendations = [recommendation]

        for recommendation_type in ("compensation", "skills"):
            recommendations.append(
                HiringRecommendation(
                    recommendation_type=recommendation_type,
                    recommendation=(f"Fixture {recommendation_type} recommendation."),
                    rationale=f"Fixture {recommendation_type} rationale.",
                    confidence="Medium",
                    supporting_posting_count=6,
                    evidence_ids=["exact_match.demand.count"],
                    limitations=["Fixture recommendation limitation."],
                )
            )

        outlook = BriefOutlook(
            classification="Competitive",
            reason="Posting evidence is sufficient but not expansive.",
            confidence="Medium",
            supporting_posting_count=6,
            methodology="Posting-based hiring heuristic.",
            limitations=["Fixture outlook limitation."],
        )

        run_notes = BriefRunNotes(
            thread_id="5cd4a3aa-2f36-4a8a-9be7-9d5f89f3f9d3",
            original_request="Backend Developer in Austin, Texas",
            clarifications=[],
            assumptions=["Inferred country_code 'us' from Austin, Texas."],
            warnings=["Preferred target of 15 relevant postings was not reached."],
            raw_postings_received=50,
            retained_postings=20,
            relevant_postings=6,
            occupational_postings=6,
            completed_assessments=20,
            failed_assessments=0,
            pending_assessments=0,
            broadening_attempts=0,
            lookback_days=30,
            coverage="sufficient",
        )

        brief = HiringBrief(
            role="Backend Developer",
            location="Austin, Texas",
            country_code="us",
            generated_at=REFERENCE_TIME,
            narrative=narrative,
            recommendations=recommendations,
            hiring_outlook=outlook,
            run_notes=run_notes,
            limitations=["Fixture brief limitation."],
        )

        if verification is None:
            verification = {
                "status": "passed" if brief_status == "verified" else "failed",
                "checks": [],
            }

        return {
            "hiring_brief": brief.model_dump(mode="json"),
            "evidence_catalog": catalog.model_dump(mode="json"),
            "market_intelligence": _fixture_intelligence().model_dump(mode="json"),
            "brief_selection": {},
            "synthesis_statistics": {"fallback_used": False},
            "brief_verification": verification,
            "brief_status": brief_status,
            "execution_status": execution_status,
        }

    return factory
