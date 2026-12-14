"""View models for the intelligence workspace.

Pure data transformation from validated backend artifacts into
rendering-ready structures. No Streamlit imports, no analytics
recomputation: every value is read from the verified report
records. Edge cases (zero or single salary observations, empty
skill extraction, missing evidence references, unavailable
fields) are modeled explicitly so components render designed
empty states instead of zeros or fabricated values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

COMPENSATION = "compensation"
DEMAND = "demand"
SKILLS = "skills"


def _metric_index(catalog: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {metric["evidence_id"]: metric for metric in catalog.get("metrics", [])}


def _metrics_of_kind(
    catalog: dict[str, Any],
    cohort: str,
    kind: str,
) -> list[dict[str, Any]]:
    return [
        metric
        for metric in catalog.get("metrics", [])
        if metric.get("cohort") == cohort and metric.get("kind") == kind
    ]


@dataclass
class SalaryView:
    """Compensation evidence for one cohort, with explicit availability."""

    availability: str  # "distribution" | "single" | "unavailable"
    currency: str | None = None
    median: float | None = None
    first_quartile: float | None = None
    third_quartile: float | None = None
    sample_size: int | None = None
    statement: str = ""
    confidence: str | None = None
    limitations: list[str] = field(default_factory=list)
    evidence_id: str | None = None


@dataclass
class EvidenceMetricView:
    evidence_id: str
    category: str
    kind: str
    cohort: str
    label: str
    statement: str
    value: Any
    percentage: Any
    supporting_posting_count: int
    denominator: Any
    posting_ids: list[str]
    confidence: str
    methodology: str
    limitations: list[str]
    currency: str | None = None
    lower_bound: float | None = None
    upper_bound: float | None = None


@dataclass
class SourcePostingView:
    posting_id: str
    title: str
    company: str
    location: str
    url: str | None
    description: str


@dataclass
class ReportViewModel:
    """Everything the report workspace renders, pre-resolved."""

    role: str
    location: str
    country_code: str
    generated_at: str
    run_notes: dict[str, Any]
    narrative: dict[str, Any]
    outlook: dict[str, Any]
    recommendations: list[dict[str, Any]]
    limitations: list[str]
    brief_verified: bool
    execution_status: str | None
    synthesis_method: str

    exact_demand: list[EvidenceMetricView]
    occupational_demand: list[EvidenceMetricView]
    exact_titles: list[EvidenceMetricView]
    salary: SalaryView
    disclosure: EvidenceMetricView | None
    skills: list[EvidenceMetricView]
    skill_coverage: dict[str, Any]
    evidence_metrics: list[EvidenceMetricView]
    catalog_limitations: list[str]
    verification: dict[str, Any]

    #: posting ID -> safe source record (may be empty in replay
    #: without retrieval artifacts; components degrade gracefully).
    sources: dict[str, SourcePostingView] = field(default_factory=dict)

    #: True only for offline artifact inspection of historical
    #: research. Fresh live runs are never historical, so a missing
    #: execution status there is a defect, not provenance.
    historical: bool = False

    @property
    def executive_summary(self) -> list[str]:
        # The primary user-facing summary is composed
        # deterministically from validated values so the recruiter
        # reads two or three coherent sentences instead of
        # concatenated evidence-catalog statements. The verified
        # narrative payload keeps every original sentence.
        from talent_scout.ui.presentation import compose_executive_summary

        composed = compose_executive_summary(self)

        if composed:
            return composed

        summary = self.narrative.get("executive_summary", [])

        sentences = [sentence for sentence in summary if isinstance(sentence, str)]

        # Consolidate repeated statements for display; the
        # verified payload keeps every original sentence.
        deduped: list[str] = []

        seen: set[str] = set()

        for sentence in sentences:
            normalized = " ".join(sentence.split()).casefold()

            if normalized in seen:
                continue

            seen.add(normalized)

            deduped.append(sentence)

        return deduped

    @property
    def consolidated_limitations(self) -> list[str]:
        """Deduplicated limitations for the primary report.

        The full, unchanged list stays in the structured JSON and
        the downloadable Markdown limitations section.
        """

        deduped: list[str] = []

        seen: set[str] = set()

        for limitation in self.limitations:
            normalized = " ".join(limitation.split()).casefold()

            if normalized in seen:
                continue

            seen.add(normalized)

            deduped.append(limitation)

        return deduped

    @property
    def primary_limitations(self) -> list[str]:
        """Most material limitations for the executive overview.

        The overview shows only the leading consolidated
        limitations; the complete technical list remains in the
        Run Notes page, the structured JSON and the downloadable
        Markdown report.
        """

        return self.consolidated_limitations[:6]

    def _cohort_posting_count(self, cohort: str) -> int | None:
        for metric in self.evidence_metrics:
            if (
                metric.cohort == cohort
                and metric.kind == "posting_count"
                and isinstance(metric.value, int)
            ):
                return metric.value

        return None

    @property
    def exact_demand_count(self) -> int | None:
        return self._cohort_posting_count("exact_match")

    @property
    def occupational_count(self) -> int | None:
        return self._cohort_posting_count("occupational")


def build_view_model(
    *,
    brief: dict[str, Any],
    catalog: dict[str, Any],
    verification: dict[str, Any] | None = None,
    execution_status: str | None = None,
    run_notes_source: dict[str, Any] | None = None,
    sources: dict[str, dict[str, Any]] | None = None,
    historical: bool = False,
) -> ReportViewModel:
    """Build the report view model from validated artifact dicts."""

    run_notes = brief.get("run_notes", {})
    narrative = brief.get("narrative", {})

    metric_views = [_metric_view(metric) for metric in catalog.get("metrics", [])]

    exact_demand = [
        view
        for view in metric_views
        if view.cohort == "exact_match"
        and view.category == DEMAND
        and view.kind
        in {"posting_count", "employer_count", "employer_frequency", "recent_postings"}
    ]

    occupational_demand = [
        view
        for view in metric_views
        if view.cohort == "occupational"
        and view.category == DEMAND
        and view.kind
        in {"posting_count", "employer_count", "employer_frequency", "recent_postings"}
    ]

    exact_titles = [
        view
        for view in metric_views
        if view.cohort == "exact_match" and view.kind == "title_frequency"
    ]

    salary = _salary_view(metric_views, cohort="exact_match")

    disclosures = [
        view
        for view in metric_views
        if view.cohort == "exact_match" and view.kind == "salary_disclosure"
    ]

    skill_views = [
        view
        for view in metric_views
        if view.cohort == "exact_match" and view.kind == "skill_frequency"
    ]

    skill_unavailable = [
        view
        for view in metric_views
        if view.cohort == "exact_match" and view.kind == "skill_unavailable"
    ]

    skill_coverage = _skill_coverage(narrative, skill_views, skill_unavailable)

    source_views = {
        posting_id: SourcePostingView(
            posting_id=record.get("posting_id", posting_id),
            title=record.get("title", "Untitled posting"),
            company=record.get("company", "Unknown employer"),
            location=record.get("location", "Unknown location"),
            url=record.get("url"),
            description=record.get("description", ""),
        )
        for posting_id, record in (sources or {}).items()
    }

    return ReportViewModel(
        role=brief.get("role", "Unknown role"),
        location=brief.get("location", "Unknown location"),
        country_code=brief.get("country_code", ""),
        generated_at=brief.get("generated_at", ""),
        run_notes=run_notes,
        narrative=narrative,
        outlook=brief.get("hiring_outlook", {}),
        recommendations=list(brief.get("recommendations", [])),
        limitations=list(brief.get("limitations", [])),
        brief_verified=brief.get("brief_status") == "verified"
        or verification is not None,
        execution_status=execution_status,
        synthesis_method=narrative.get("synthesis_method", "unknown"),
        exact_demand=exact_demand,
        occupational_demand=occupational_demand,
        exact_titles=exact_titles,
        salary=salary,
        disclosure=disclosures[0] if disclosures else None,
        skills=skill_views,
        skill_coverage=skill_coverage,
        evidence_metrics=metric_views,
        catalog_limitations=list(catalog.get("limitations", [])),
        verification=verification or {},
        sources=source_views,
        historical=historical,
    )


def _metric_view(metric: dict[str, Any]) -> EvidenceMetricView:
    return EvidenceMetricView(
        evidence_id=metric.get("evidence_id", ""),
        category=metric.get("category", ""),
        kind=metric.get("kind", ""),
        cohort=metric.get("cohort", ""),
        label=metric.get("label", ""),
        statement=metric.get("statement", ""),
        value=metric.get("value"),
        percentage=metric.get("percentage"),
        supporting_posting_count=metric.get("supporting_posting_count", 0),
        denominator=metric.get("denominator"),
        posting_ids=list(metric.get("posting_ids", [])),
        confidence=metric.get("confidence", "Low"),
        methodology=metric.get("methodology", ""),
        limitations=list(metric.get("limitations", [])),
        currency=metric.get("currency"),
        lower_bound=metric.get("lower_bound"),
        upper_bound=metric.get("upper_bound"),
    )


def _salary_view(
    metric_views: list[EvidenceMetricView],
    *,
    cohort: str,
) -> SalaryView:
    distribution = [
        view
        for view in metric_views
        if view.cohort == cohort and view.kind == "salary_distribution"
    ]

    unavailable = [
        view
        for view in metric_views
        if view.cohort == cohort and view.kind == "salary_unavailable"
    ]

    if distribution:
        metric = distribution[0]

        single = metric.supporting_posting_count == 1

        return SalaryView(
            availability="single" if single else "distribution",
            currency=metric.currency,
            median=metric.value,
            first_quartile=metric_value(metric, "lower_bound"),
            third_quartile=metric_value(metric, "upper_bound"),
            sample_size=metric.supporting_posting_count,
            statement=metric.statement,
            confidence=metric.confidence,
            limitations=list(metric.limitations),
            evidence_id=metric.evidence_id,
        )

    if unavailable:
        metric = unavailable[0]

        return SalaryView(
            availability="unavailable",
            statement=metric.statement,
            confidence=metric.confidence,
            limitations=list(metric.limitations),
            evidence_id=metric.evidence_id,
        )

    return SalaryView(
        availability="unavailable",
        statement="No salary benchmark evidence is present in the catalog.",
    )


def metric_value(metric: EvidenceMetricView, key: str) -> float | None:
    raw = getattr(metric, key, None)

    return raw if isinstance(raw, (int, float)) else None


def _skill_coverage(
    narrative: dict[str, Any],
    skill_views: list[EvidenceMetricView],
    unavailable: list[EvidenceMetricView],
) -> dict[str, Any]:
    insights = narrative.get("skill_insights", [])

    return {
        "available": bool(skill_views),
        "unavailable_statement": (unavailable[0].statement if unavailable else None),
        "selected_count": len(insights),
    }


def competency_frequencies(
    view: ReportViewModel,
) -> list[dict[str, Any]]:
    """Skill frequency rows with posting-level breakdowns."""

    rows = []

    for metric in view.skills:
        rows.append(
            {
                "competency": metric.label,
                "postings": metric.supporting_posting_count,
                "denominator": metric.denominator,
                "percentage": metric.percentage,
                "confidence": metric.confidence,
                "evidence_id": metric.evidence_id,
                "limitations": metric.limitations,
            }
        )

    return rows


def recommendation_rows(
    view: ReportViewModel,
) -> list[dict[str, Any]]:
    """Recommendations with rationale, confidence and evidence."""

    rows = []

    for recommendation in view.recommendations:
        rows.append(
            {
                "type": recommendation.get("recommendation_type", ""),
                "recommendation": recommendation.get("recommendation", ""),
                "rationale": recommendation.get("rationale", ""),
                "confidence": recommendation.get("confidence", "Low"),
                "supporting_posting_count": recommendation.get(
                    "supporting_posting_count", 0
                ),
                "evidence_ids": list(recommendation.get("evidence_ids", [])),
                "limitations": list(recommendation.get("limitations", [])),
            }
        )

    return rows


def resolve_metric(
    view: ReportViewModel,
    evidence_id: str,
) -> EvidenceMetricView | None:
    """Resolve one evidence reference; missing IDs stay explicit."""

    for metric in view.evidence_metrics:
        if metric.evidence_id == evidence_id:
            return metric

    return None


def employer_distribution(
    view: ReportViewModel,
    *,
    cohort: str = "exact_match",
) -> list[dict[str, Any]]:
    """Employer frequency rows with denominators preserved."""

    rows = []

    for metric in view.evidence_metrics:
        if metric.cohort == cohort and metric.kind == "employer_frequency":
            rows.append(
                {
                    "employer": metric.label,
                    "postings": metric.supporting_posting_count,
                    "denominator": metric.denominator,
                    "percentage": metric.percentage,
                    "evidence_id": metric.evidence_id,
                }
            )

    return rows


def recency_distribution(view: ReportViewModel) -> dict[str, Any]:
    """Recency metric rows for the exact-match cohort."""

    rows = []

    for metric in view.evidence_metrics:
        if metric.cohort == "exact_match" and metric.kind == "recent_postings":
            rows.append(
                {
                    "label": metric.label,
                    "postings": metric.supporting_posting_count,
                    "denominator": metric.denominator,
                    "evidence_id": metric.evidence_id,
                    "statement": metric.statement,
                }
            )

    return {"rows": rows, "metrics": recency_metrics(view)}


def recency_metrics(view: ReportViewModel) -> dict[str, int | None]:
    run_notes = view.run_notes

    recent = next(
        (
            metric
            for metric in view.evidence_metrics
            if metric.cohort == "exact_match" and metric.kind == "recent_postings"
        ),
        None,
    )

    return {
        "recent": recent.supporting_posting_count if recent else None,
        "total": recent.denominator if recent else None,
        "retained": run_notes.get("retained_postings"),
    }


def title_distribution(view: ReportViewModel) -> list[dict[str, Any]]:
    rows = []

    for metric in view.exact_titles:
        rows.append(
            {
                "title": metric.label,
                "postings": metric.supporting_posting_count,
                "denominator": metric.denominator,
                "percentage": metric.percentage,
                "evidence_id": metric.evidence_id,
            }
        )

    return rows
