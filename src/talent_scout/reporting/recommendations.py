from __future__ import annotations

from talent_scout.evidence.verification import index_catalog
from talent_scout.reporting.selection import (
    is_actionable_skill,
    require_metric,
    salary_metric,
)
from talent_scout.schemas.brief import (
    BriefNarrative,
    EvidenceCatalog,
    HiringRecommendation,
)


def build_title_recommendation(
    catalog: EvidenceCatalog,
) -> HiringRecommendation:
    count = require_metric(catalog, "posting_count")

    titles = sorted(
        [
            metric
            for metric in catalog.metrics
            if metric.cohort == "exact_match" and metric.kind == "title_frequency"
        ],
        key=lambda metric: (
            -metric.supporting_posting_count,
            metric.label.casefold(),
        ),
    )

    # Retain the requested title unless the evidence
    # supports a defensible alternative.
    for title in titles:
        if (
            title.confidence in {"High", "Medium"}
            and title.supporting_posting_count >= 10
            and title.percentage is not None
            and title.percentage >= 50
        ):
            return HiringRecommendation(
                recommendation_type="title",
                recommendation=(
                    f"Consider advertising as '{title.label}' "
                    "after confirming that the title preserves "
                    "the requested responsibilities and seniority."
                ),
                rationale=title.statement,
                confidence=title.confidence,
                supporting_posting_count=(title.supporting_posting_count),
                evidence_ids=[title.evidence_id],
                limitations=title.limitations,
            )

    return HiringRecommendation(
        recommendation_type="title",
        recommendation=(
            f"Retain '{catalog.role}' as the primary hiring "
            "title until stronger evidence supports a change."
        ),
        rationale=(
            "The available title distribution does not justify "
            "replacing the requested hiring title."
        ),
        confidence="Low",
        supporting_posting_count=count.supporting_posting_count,
        evidence_ids=[
            count.evidence_id,
            *[title.evidence_id for title in titles[:3]],
        ],
        limitations=[
            "The requested title is retained as a conservative "
            "planning decision, not a proven market optimum."
        ],
    )


def build_compensation_recommendation(
    catalog: EvidenceCatalog,
) -> HiringRecommendation:
    salary = salary_metric(catalog)

    disclosure = require_metric(
        catalog,
        "salary_disclosure",
    )

    evidence_ids = [
        disclosure.evidence_id,
        salary.evidence_id,
    ]

    if salary.kind == "salary_unavailable":
        return HiringRecommendation(
            recommendation_type="compensation",
            recommendation=(
                "Do not establish a numerical salary band "
                "from this sample. Obtain additional "
                "employer-disclosed compensation data."
            ),
            rationale=salary.statement,
            confidence="Low",
            supporting_posting_count=0,
            evidence_ids=evidence_ids,
            limitations=salary.limitations,
        )

    if salary.confidence == "Low":
        recommendation = (
            "Treat the observed annual salary distribution "
            "as preliminary context only. Validate the budget "
            "against additional disclosed salary observations "
            "before publishing a compensation range."
        )

    else:
        recommendation = (
            f"Use the observed annual salary midpoint interval "
            f"of {salary.currency} "
            f"{salary.lower_bound:,.2f} to "
            f"{salary.upper_bound:,.2f} as an initial "
            f"budgeting reference, with a median of "
            f"{salary.currency} {salary.value:,.2f}. "
            "Adjust for role scope and internal pay equity."
        )

    return HiringRecommendation(
        recommendation_type="compensation",
        recommendation=recommendation,
        rationale=salary.statement,
        confidence=salary.confidence,
        supporting_posting_count=(salary.supporting_posting_count),
        evidence_ids=evidence_ids,
        limitations=salary.limitations
        + [
            "Advertised salary midpoints are not verified "
            "employee earnings or accepted offer amounts."
        ],
    )


def build_skills_recommendation(
    catalog: EvidenceCatalog,
    narrative: BriefNarrative,
) -> HiringRecommendation:
    index = index_catalog(catalog)

    selected = [
        index[insight.evidence_id]
        for insight in narrative.skill_insights
        if is_actionable_skill(index[insight.evidence_id])
    ]

    if not selected:
        return HiringRecommendation(
            recommendation_type="skills",
            recommendation=(
                "Confirm the priority competency list with "
                "the hiring manager before establishing "
                "mandatory screening requirements."
            ),
            rationale=(
                "No sufficiently actionable competency "
                "selection was available from the evidence."
            ),
            confidence="Low",
            supporting_posting_count=0,
            evidence_ids=[insight.evidence_id for insight in narrative.skill_insights],
            limitations=[
                "Missing or weak skill evidence does not "
                "establish that a competency is unnecessary."
            ],
        )

    labels = ", ".join(metric.label for metric in selected)

    posting_ids = {
        posting_id for metric in selected for posting_id in metric.posting_ids
    }

    levels = {
        "Low": 1,
        "Medium": 2,
        "High": 3,
    }

    confidence = min(
        (metric.confidence for metric in selected),
        key=lambda level: levels[level],
    )

    return HiringRecommendation(
        recommendation_type="skills",
        recommendation=(
            f"Evaluate the following observed competencies "
            f"with the hiring manager: {labels}. "
            "Use them as candidate screening topics only "
            "after confirming their relevance to the role."
        ),
        rationale=(
            "These competencies were observed in verified "
            "posting text and selected from the exact-match "
            "evidence catalog."
        ),
        confidence=confidence,
        supporting_posting_count=len(posting_ids),
        evidence_ids=[metric.evidence_id for metric in selected],
        limitations=[
            "Observed mentions are not automatically mandatory qualifications.",
            "Supporting posting count is the union of "
            "referenced posting IDs, not the sum of "
            "individual skill frequencies.",
        ],
    )


def build_recommendations(
    catalog: EvidenceCatalog,
    narrative: BriefNarrative,
) -> list[HiringRecommendation]:
    return [
        build_title_recommendation(catalog),
        build_compensation_recommendation(catalog),
        build_skills_recommendation(
            catalog,
            narrative,
        ),
    ]
