from __future__ import annotations

from talent_scout.evidence.catalog import build_evidence_catalog
from talent_scout.schemas.brief import (
    BriefInsight,
    BriefNarrative,
    BriefSelection,
    EvidenceCatalog,
    EvidenceMetric,
)
from talent_scout.schemas.intelligence import MarketIntelligence


class EvidenceVerificationError(ValueError):
    """Raised when report evidence violates its contract."""


def index_catalog(
    catalog: EvidenceCatalog,
) -> dict[str, EvidenceMetric]:
    index = {}

    for metric in catalog.metrics:
        if metric.evidence_id in index:
            raise EvidenceVerificationError("Duplicate evidence identifier.")

        index[metric.evidence_id] = metric

    return index


def verify_catalog_integrity(
    catalog: EvidenceCatalog,
    intelligence: MarketIntelligence,
) -> None:
    """
    Reconstruct the trusted catalog from original analytics.

    Comparing the complete validated representation detects
    modified values, confidence, statements, denominators,
    methodology, limitations and posting references.
    """

    expected = build_evidence_catalog(intelligence)

    if catalog.model_dump(mode="json") != expected.model_dump(mode="json"):
        raise EvidenceVerificationError(
            "Evidence catalog differs from trusted analytics."
        )

    allowed_ids = {
        "exact_match": set(intelligence.market.exact_match.demand.evidence.posting_ids),
        "occupational": set(
            intelligence.market.occupational.demand.evidence.posting_ids
        ),
    }

    for metric in catalog.metrics:
        if not set(metric.posting_ids).issubset(allowed_ids[metric.cohort]):
            raise EvidenceVerificationError(
                f"Evidence outside cohort: {metric.evidence_id}"
            )


def resolve_selection(
    evidence_ids: list[str],
    index: dict[str, EvidenceMetric],
    *,
    category: str | None = None,
) -> list[EvidenceMetric]:
    if len(evidence_ids) != len(set(evidence_ids)):
        raise EvidenceVerificationError("Duplicate evidence IDs within a section.")

    resolved = []

    for evidence_id in evidence_ids:
        metric = index.get(evidence_id)

        if metric is None:
            raise EvidenceVerificationError("Unknown evidence identifier.")

        if metric.cohort != "exact_match":
            raise EvidenceVerificationError(
                "Primary brief cannot substitute occupational evidence."
            )

        if category is not None and metric.category != category:
            raise EvidenceVerificationError("Evidence category does not match section.")

        resolved.append(metric)

    return resolved


def verify_selection(
    selection: BriefSelection,
    catalog: EvidenceCatalog,
) -> None:
    index = index_catalog(catalog)

    summary = resolve_selection(
        selection.summary_evidence_ids,
        index,
    )

    demand = resolve_selection(
        selection.demand_evidence_ids,
        index,
        category="demand",
    )

    compensation = resolve_selection(
        selection.compensation_evidence_ids,
        index,
        category="compensation",
    )

    skills = resolve_selection(
        selection.skill_evidence_ids,
        index,
        category="skills",
    )

    if not any(metric.kind == "posting_count" for metric in summary):
        raise EvidenceVerificationError("Summary must include confirmed posting count.")

    if not any(metric.kind == "posting_count" for metric in demand):
        raise EvidenceVerificationError("Demand section must include posting count.")

    # Mandatory demand categories: the narrative cannot omit
    # identified employers, posting recency, or the leading
    # observed employer when such evidence exists.
    for mandatory_kind in ("employer_count", "recent_postings"):
        if not any(metric.kind == mandatory_kind for metric in demand):
            raise EvidenceVerificationError(
                f"Demand section must include {mandatory_kind} evidence."
            )

    employer_frequencies_exist = any(
        metric.cohort == "exact_match" and metric.kind == "employer_frequency"
        for metric in catalog.metrics
    )

    if employer_frequencies_exist and not any(
        metric.kind == "employer_frequency" for metric in demand
    ):
        raise EvidenceVerificationError(
            "Demand section must include the leading observed employer."
        )

    compensation_kinds = {metric.kind for metric in compensation}

    if "salary_disclosure" not in compensation_kinds:
        raise EvidenceVerificationError("Salary disclosure metric is required.")

    benchmark_exists = any(
        metric.cohort == "exact_match" and metric.kind == "salary_distribution"
        for metric in catalog.metrics
    )

    expected_salary_kind = (
        "salary_distribution" if benchmark_exists else "salary_unavailable"
    )

    if expected_salary_kind not in compensation_kinds:
        raise EvidenceVerificationError(
            "Compensation benchmark or explicit unavailability is required."
        )

    skill_metrics_exist = any(
        metric.cohort == "exact_match" and metric.kind == "skill_frequency"
        for metric in catalog.metrics
    )

    if skill_metrics_exist:
        if any(metric.kind != "skill_frequency" for metric in skills):
            raise EvidenceVerificationError("Invalid skill evidence selection.")

    else:
        if len(skills) != 1:
            raise EvidenceVerificationError(
                "Missing skill evidence requires one unavailability metric."
            )

        if skills[0].kind != "skill_unavailable":
            raise EvidenceVerificationError("Missing skill evidence was not disclosed.")


def create_insight(
    metric: EvidenceMetric,
) -> BriefInsight:
    return BriefInsight(
        insight_id=f"insight:{metric.evidence_id}",
        category=metric.category,
        cohort=metric.cohort,
        statement=metric.statement,
        confidence=metric.confidence,
        supporting_posting_count=(metric.supporting_posting_count),
        denominator=metric.denominator,
        evidence_id=metric.evidence_id,
        posting_ids=metric.posting_ids,
        limitations=metric.limitations,
    )


def verify_narrative(
    narrative: BriefNarrative,
    catalog: EvidenceCatalog,
) -> None:
    index = index_catalog(catalog)

    selection = BriefSelection(
        summary_evidence_ids=narrative.summary_evidence_ids,
        demand_evidence_ids=[item.evidence_id for item in narrative.demand_insights],
        compensation_evidence_ids=[
            item.evidence_id for item in narrative.compensation_insights
        ],
        skill_evidence_ids=[item.evidence_id for item in narrative.skill_insights],
    )

    verify_selection(selection, catalog)

    for statement, evidence_id in zip(
        narrative.executive_summary,
        narrative.summary_evidence_ids,
        strict=True,
    ):
        if statement != index[evidence_id].statement:
            raise EvidenceVerificationError(
                "Executive summary contains an unverified factual statement."
            )

    groups = (
        ("demand", narrative.demand_insights),
        ("compensation", narrative.compensation_insights),
        ("skills", narrative.skill_insights),
    )

    for category, insights in groups:
        for insight in insights:
            metric = index.get(insight.evidence_id)

            if metric is None:
                raise EvidenceVerificationError("Insight references unknown evidence.")

            if metric.category != category:
                raise EvidenceVerificationError("Insight category mismatch.")

            expected = create_insight(metric)

            if insight.model_dump(mode="json") != expected.model_dump(mode="json"):
                raise EvidenceVerificationError(
                    "Insight differs from its trusted evidence record."
                )


def build_verified_narrative(
    selection: BriefSelection,
    catalog: EvidenceCatalog,
    intelligence: MarketIntelligence,
    *,
    synthesis_method: str = "llm_verified",
) -> BriefNarrative:
    verify_catalog_integrity(
        catalog,
        intelligence,
    )

    verify_selection(
        selection,
        catalog,
    )

    index = index_catalog(catalog)

    narrative = BriefNarrative(
        executive_summary=[
            index[evidence_id].statement
            for evidence_id in selection.summary_evidence_ids
        ],
        summary_evidence_ids=selection.summary_evidence_ids,
        demand_insights=[
            create_insight(index[evidence_id])
            for evidence_id in selection.demand_evidence_ids
        ],
        compensation_insights=[
            create_insight(index[evidence_id])
            for evidence_id in (selection.compensation_evidence_ids)
        ],
        skill_insights=[
            create_insight(index[evidence_id])
            for evidence_id in selection.skill_evidence_ids
        ],
        synthesis_method=synthesis_method,
    )

    verify_narrative(
        narrative,
        catalog,
    )

    return narrative
