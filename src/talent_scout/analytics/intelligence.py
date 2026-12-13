from __future__ import annotations

from talent_scout.analytics.confidence import assess_confidence
from talent_scout.analytics.outlook import classify_outlook
from talent_scout.analytics.skill_aggregation import aggregate_skills
from talent_scout.schemas.analytics import (
    CohortAnalytics,
    MarketAnalytics,
)
from talent_scout.schemas.intelligence import (
    CohortConfidence,
    MarketIntelligence,
)
from talent_scout.schemas.skills import (
    PostingSkillAssessment,
    SkillsIntelligence,
)


def calculate_cohort_confidence(
    analytics: CohortAnalytics,
    skills: SkillsIntelligence,
    coverage: str,
) -> CohortConfidence:
    demand = analytics.demand
    compensation = analytics.compensation

    total = demand.posting_count

    known_date_coverage = 100 * demand.recency.known_dates / total if total else 0.0

    employer_coverage = (
        100 * demand.postings_with_known_employer / total if total else 0.0
    )

    common = {
        "cohort_size": total,
        "coverage": coverage,
        "employer_concentration": (demand.largest_employer_share),
    }

    demand_confidence = assess_confidence(
        supporting_postings=total,
        assessment_coverage=employer_coverage,
        **common,
    )

    recency_confidence = assess_confidence(
        supporting_postings=demand.recency.known_dates,
        assessment_coverage=known_date_coverage,
        **common,
    )

    compensation_confidence = assess_confidence(
        supporting_postings=compensation.usable_salary_count,
        compensation=True,
        **common,
    )

    skill_evidence_ids = {
        posting_id
        for frequency in skills.frequencies
        for posting_id in frequency.posting_ids
    }

    skill_evidence_coverage = 100.0 * len(skill_evidence_ids) / total if total else 0.0

    skills_confidence = assess_confidence(
        supporting_postings=len(skill_evidence_ids),
        assessment_coverage=skill_evidence_coverage,
        **common,
    )

    skill_metrics = {
        frequency.canonical_name: assess_confidence(
            supporting_postings=frequency.posting_count,
            assessment_coverage=(skills.extraction_coverage_percentage),
            **common,
        )
        for frequency in skills.frequencies
    }

    return CohortConfidence(
        demand=demand_confidence,
        recency=recency_confidence,
        compensation=compensation_confidence,
        skills=skills_confidence,
        skill_metrics=skill_metrics,
    )


def build_market_intelligence(
    market: MarketAnalytics,
    assessments: list[PostingSkillAssessment],
    minimum_postings: int,
    has_mandatory_constraints: bool,
    inference_statistics: dict | None = None,
) -> MarketIntelligence:
    exact_ids = market.exact_match.demand.evidence.posting_ids

    occupational_ids = market.occupational.demand.evidence.posting_ids

    allowed_ids = set(occupational_ids)

    if any(assessment.posting_id not in allowed_ids for assessment in assessments):
        raise ValueError("Skill assessment outside occupational cohort.")

    exact_skills = aggregate_skills(
        posting_ids=exact_ids,
        assessments=assessments,
        cohort="exact_match",
    )

    occupational_skills = aggregate_skills(
        posting_ids=occupational_ids,
        assessments=assessments,
        cohort="occupational",
    )

    coverage = market.context.coverage

    exact_confidence = calculate_cohort_confidence(
        market.exact_match,
        exact_skills,
        coverage,
    )

    occupational_confidence = calculate_cohort_confidence(
        market.occupational,
        occupational_skills,
        coverage,
    )

    demand = market.exact_match.demand

    occupational_total = market.occupational.demand.posting_count

    assessment_completeness = (
        100.0 * occupational_skills.completed_assessments / occupational_total
        if occupational_total
        else 0.0
    )

    outlook = classify_outlook(
        exact_count=demand.posting_count,
        occupational_count=occupational_total,
        unique_employers=demand.unique_employers,
        recent_count=demand.recency.posted_last_7_days,
        coverage=coverage,
        minimum_postings=minimum_postings,
        has_mandatory_constraints=has_mandatory_constraints,
        confidence=exact_confidence.demand.level,
        employer_concentration=demand.largest_employer_share,
        assessment_completeness=assessment_completeness,
    )

    limitations = list(market.limitations)

    limitations.extend(exact_skills.limitations)
    limitations.extend(occupational_skills.limitations)
    completed_assessments = [
        assessment
        for assessment in assessments
        if assessment.execution_status == "completed"
    ]

    assessments_with_skills = [
        assessment for assessment in completed_assessments if assessment.skills
    ]

    if completed_assessments:
        evidence_availability = (
            100.0 * len(assessments_with_skills) / len(completed_assessments)
        )

        limitations.append(
            "Verified skill evidence was available in "
            f"{len(assessments_with_skills)}/"
            f"{len(completed_assessments)} successfully "
            f"assessed occupational postings "
            f"({evidence_availability:.2f}%)."
        )

    if completed_assessments and not assessments_with_skills:
        limitations.append(
            "No verified skill mentions were available in "
            "the assessed posting text. Completed assessment "
            "coverage does not establish that the source "
            "descriptions contained sufficient skill evidence."
        )

    limitations.append(
        "Provider descriptions may be truncated; "
        "unobserved qualifications must not be inferred."
    )

    limitations.append(
        "Skill extraction prioritizes up to 12 competencies "
        "per posting and is not an exhaustive inventory."
    )

    limitations.append(
        "Skill evidence validation combines source matching "
        "with heuristic competency and requirement checks; "
        "semantic accuracy is not guaranteed."
    )

    limitations.append(
        "Skill frequencies use successfully assessed postings as their denominator."
    )

    limitations.append(
        "Confidence thresholds are heuristic and have not "
        "been statistically calibrated."
    )

    limitations.append(
        "Hiring outlook is based on observed job postings; "
        "candidate supply and time-to-fill are unavailable."
    )

    return MarketIntelligence(
        market=market,
        exact_match_skills=exact_skills,
        occupational_skills=occupational_skills,
        exact_match_confidence=exact_confidence,
        occupational_confidence=occupational_confidence,
        outlook=outlook,
        skill_inference_statistics=inference_statistics or {},
        limitations=list(dict.fromkeys(limitations)),
    )
