from __future__ import annotations

from pydantic import Field

from talent_scout.analytics.skill_quality import (
    TRANSFERABLE_CATEGORIES,
    classify_competency,
)
from talent_scout.evidence.verification import (
    EvidenceVerificationError,
    index_catalog,
    verify_selection,
)
from talent_scout.schemas.brief import (
    BriefSelection,
    EvidenceCatalog,
    EvidenceMetric,
)
from talent_scout.schemas.evidence import AnalyticsModel


class DiscretionarySelection(AnalyticsModel):
    demand_evidence_ids: list[str] = Field(max_length=2)
    skill_evidence_ids: list[str] = Field(max_length=5)


# Mandatory demand categories inserted deterministically before
# any LLM selection. The narrative cannot omit confirmed posting
# volume, identified employers, posting recency or the leading
# observed employer when such evidence exists.
MANDATORY_DEMAND_KINDS = (
    "posting_count",
    "employer_count",
    "recent_postings",
)


NOISY_SKILL_LABELS = frozenset(
    {
        "digital",
        "compatibility",
        "adoption playbooks",
        "cross-service issues",
        "capacity optimizations",
        "directed buy programs",
        "business outcomes",
        "deliverables",
        "responsibilities",
    }
)


CONFIDENCE_ORDER = {
    "High": 3,
    "Medium": 2,
    "Low": 1,
}


def is_actionable_skill(metric: EvidenceMetric) -> bool:
    if metric.kind != "skill_frequency":
        return False

    label = " ".join(metric.label.casefold().split())

    if label in NOISY_SKILL_LABELS:
        return False

    if len(label) < 2 or len(label) > 100:
        return False

    # Contextual phrases (personality adjectives, orientation
    # slogans, business-process noise) are never actionable.
    # Domain-specific knowledge remains actionable evidence;
    # it is ranked separately from transferable competencies.
    category = classify_competency(
        metric.label,
        metric.statement,
        metric.competency_category,
    )

    if category == "contextual":
        return False

    return metric.supporting_posting_count > 0


def exact_metrics(
    catalog: EvidenceCatalog,
) -> list[EvidenceMetric]:
    return [metric for metric in catalog.metrics if metric.cohort == "exact_match"]


def require_metric(
    catalog: EvidenceCatalog,
    kind: str,
) -> EvidenceMetric:
    matches = [metric for metric in exact_metrics(catalog) if metric.kind == kind]

    if len(matches) != 1:
        raise EvidenceVerificationError(f"Expected one mandatory metric: {kind}")

    return matches[0]


def salary_metric(
    catalog: EvidenceCatalog,
) -> EvidenceMetric:
    matches = [
        metric
        for metric in exact_metrics(catalog)
        if metric.kind
        in {
            "salary_distribution",
            "salary_unavailable",
        }
    ]

    if len(matches) != 1:
        raise EvidenceVerificationError("Expected one salary benchmark status.")

    return matches[0]


def _transferable_rank(metric: EvidenceMetric) -> int:
    category = classify_competency(
        metric.label,
        metric.statement,
        metric.competency_category,
    )

    return 0 if category in TRANSFERABLE_CATEGORIES else 1


def ranked_skills(
    catalog: EvidenceCatalog,
) -> list[EvidenceMetric]:
    return sorted(
        [metric for metric in exact_metrics(catalog) if is_actionable_skill(metric)],
        key=lambda metric: (
            _transferable_rank(metric),
            -CONFIDENCE_ORDER[metric.confidence],
            -metric.supporting_posting_count,
            metric.label.casefold(),
            metric.evidence_id,
        ),
    )


def leading_employer_metric(
    catalog: EvidenceCatalog,
) -> EvidenceMetric | None:
    """Return the strongest observed employer frequency, if any."""

    employers = [
        metric
        for metric in exact_metrics(catalog)
        if metric.kind == "employer_frequency"
    ]

    if not employers:
        return None

    return sorted(
        employers,
        key=lambda metric: (
            -metric.supporting_posting_count,
            metric.evidence_id,
        ),
    )[0]


def mandatory_demand_ids(
    catalog: EvidenceCatalog,
) -> list[str]:
    """Deterministically resolve mandatory demand evidence."""

    identifiers = [
        require_metric(catalog, kind).evidence_id for kind in MANDATORY_DEMAND_KINDS
    ]

    employer = leading_employer_metric(catalog)

    if employer is not None:
        identifiers.append(employer.evidence_id)

    return identifiers


def validate_discretionary_selection(
    selection: DiscretionarySelection,
    catalog: EvidenceCatalog,
) -> None:
    index = index_catalog(catalog)

    groups = (
        ("demand", selection.demand_evidence_ids),
        ("skills", selection.skill_evidence_ids),
    )

    for category, identifiers in groups:
        if len(identifiers) != len(set(identifiers)):
            raise EvidenceVerificationError("Duplicate discretionary evidence.")

        for identifier in identifiers:
            metric = index.get(identifier)

            if metric is None:
                raise EvidenceVerificationError("Unknown discretionary evidence.")

            if metric.cohort != "exact_match":
                raise EvidenceVerificationError(
                    "Discretionary evidence crosses cohorts."
                )

            if metric.category != category:
                raise EvidenceVerificationError(
                    "Discretionary evidence category mismatch."
                )

            if metric.kind == "posting_count":
                raise EvidenceVerificationError(
                    "Posting count is assembled automatically."
                )

            if category == "skills" and not is_actionable_skill(metric):
                raise EvidenceVerificationError(
                    "Selected competency is not actionable."
                )


def assemble_selection(
    discretionary: DiscretionarySelection,
    catalog: EvidenceCatalog,
) -> BriefSelection:
    validate_discretionary_selection(
        discretionary,
        catalog,
    )

    count = require_metric(catalog, "posting_count")
    disclosure = require_metric(catalog, "salary_disclosure")
    salary = salary_metric(catalog)

    # Mandatory demand evidence is inserted deterministically
    # before discretionary LLM selections; duplicates resolve
    # in favour of the mandatory record.
    demand_ids = list(
        dict.fromkeys(
            [
                *mandatory_demand_ids(catalog),
                *discretionary.demand_evidence_ids,
            ]
        )
    )[:6]

    skill_ids = discretionary.skill_evidence_ids.copy()

    if not skill_ids:
        skill_ids = [metric.evidence_id for metric in ranked_skills(catalog)[:5]]

    if not skill_ids:
        unavailable = [
            metric.evidence_id
            for metric in exact_metrics(catalog)
            if metric.kind == "skill_unavailable"
        ]

        if unavailable:
            skill_ids = unavailable[:1]
        else:
            # Existing verifier requires at least one observed
            # skill when frequency metrics exist. Such mentions
            # may appear as observations, not recommendations.
            skill_ids = [
                metric.evidence_id
                for metric in exact_metrics(catalog)
                if metric.kind == "skill_frequency"
            ][:1]

    summary_ids = [
        count.evidence_id,
        salary.evidence_id,
    ]

    if skill_ids:
        summary_ids.append(skill_ids[0])

    selection = BriefSelection(
        summary_evidence_ids=summary_ids,
        demand_evidence_ids=demand_ids,
        compensation_evidence_ids=[
            disclosure.evidence_id,
            salary.evidence_id,
        ],
        skill_evidence_ids=skill_ids,
    )

    verify_selection(selection, catalog)

    return selection


def deterministic_selection(
    catalog: EvidenceCatalog,
) -> BriefSelection:
    # Mandatory demand evidence (posting count, identified
    # employers, recency, leading employer) is inserted by
    # assemble_selection; no discretionary demand selection is
    # required for the deterministic fallback.
    skills = [metric.evidence_id for metric in ranked_skills(catalog)[:5]]

    return assemble_selection(
        DiscretionarySelection(
            demand_evidence_ids=[],
            skill_evidence_ids=skills,
        ),
        catalog,
    )
