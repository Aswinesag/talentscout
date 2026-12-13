from __future__ import annotations

from talent_scout.analytics.confidence import (
    ConfidenceAssessment,
    assess_confidence,
)
from talent_scout.schemas.analytics import CohortAnalytics
from talent_scout.schemas.brief import (
    EvidenceCatalog,
    EvidenceMetric,
)
from talent_scout.schemas.evidence import EvidenceReference
from talent_scout.schemas.intelligence import (
    CohortConfidence,
    MarketIntelligence,
)
from talent_scout.schemas.skills import SkillsIntelligence


def deduplicate_text(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def cohort_label(cohort: str) -> str:
    if cohort == "exact_match":
        return "exact-match sample"

    return "broader occupational sample"


def format_amount(value: float) -> str:
    return f"{value:,.2f}"


def build_metric(
    *,
    evidence_id: str,
    category: str,
    kind: str,
    label: str,
    statement: str,
    evidence: EvidenceReference,
    confidence: ConfidenceAssessment,
    value: int | float | None = None,
    percentage: float | None = None,
    currency: str | None = None,
    period: str | None = None,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
    competency_category: str | None = None,
    limitations: list[str] | None = None,
) -> EvidenceMetric:
    return EvidenceMetric(
        evidence_id=evidence_id,
        category=category,
        kind=kind,
        cohort=evidence.cohort,
        label=label,
        statement=statement,
        value=value,
        percentage=percentage,
        currency=currency,
        period=period,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        competency_category=competency_category,
        supporting_posting_count=(evidence.supporting_posting_count),
        denominator=evidence.denominator,
        posting_ids=sorted(evidence.posting_ids),
        confidence=confidence.level,
        confidence_reasons=confidence.reasons,
        methodology=evidence.methodology,
        limitations=deduplicate_text(evidence.limitations + (limitations or [])),
    )


def create_reference(
    *,
    metric_id: str,
    cohort: str,
    posting_ids: list[str],
    denominator: int,
    methodology: str,
    limitations: list[str] | None = None,
) -> EvidenceReference:
    ids = sorted(set(posting_ids))

    return EvidenceReference(
        metric_id=metric_id,
        cohort=cohort,
        posting_ids=ids,
        supporting_posting_count=len(ids),
        denominator=denominator,
        methodology=methodology,
        limitations=limitations or [],
    )


def metric_confidence(
    analytics: CohortAnalytics,
    coverage: str,
    supporting_count: int,
    *,
    assessment_coverage: float = 100.0,
    compensation: bool = False,
) -> ConfidenceAssessment:
    return assess_confidence(
        supporting_postings=supporting_count,
        cohort_size=analytics.demand.posting_count,
        coverage=coverage,
        assessment_coverage=assessment_coverage,
        employer_concentration=(analytics.demand.largest_employer_share),
        compensation=compensation,
    )


def build_demand_metrics(
    analytics: CohortAnalytics,
    confidence: CohortConfidence,
    coverage: str,
) -> list[EvidenceMetric]:
    demand = analytics.demand
    prefix = analytics.cohort
    scope = cohort_label(prefix)

    total = demand.posting_count

    metrics = [
        build_metric(
            evidence_id=f"{prefix}.demand.count",
            category="demand",
            kind="posting_count",
            label="Confirmed posting count",
            statement=(
                f"The {scope} contains {total} confirmed job "
                f"posting{'' if total == 1 else 's'}."
            ),
            value=total,
            evidence=demand.evidence,
            confidence=confidence.demand,
            limitations=demand.limitations,
        )
    ]

    # Employer count is calculated from known employer
    # records, not from the number of employer labels
    # displayed in the top-employer list.
    known = demand.postings_with_known_employer

    metrics.append(
        build_metric(
            evidence_id=f"{prefix}.demand.employers",
            category="demand",
            kind="employer_count",
            label="Unique identified employers",
            statement=(
                f"The {scope} contains "
                f"{demand.unique_employers} identified "
                f"employer{'' if demand.unique_employers == 1 else 's'}, "
                f"with employer information "
                f"available for {known} of {total} postings."
            ),
            value=demand.unique_employers,
            evidence=demand.evidence,
            confidence=confidence.demand,
            limitations=demand.limitations,
        )
    )

    for index, employer in enumerate(
        demand.top_employers[:5],
        start=1,
    ):
        metrics.append(
            build_metric(
                evidence_id=(f"{prefix}.demand.employer.{index:03d}"),
                category="demand",
                kind="employer_frequency",
                label=employer.label,
                statement=(
                    f"{employer.label} accounts for "
                    f"{employer.count} of "
                    f"{employer.evidence.denominator} "
                    f"postings in the {scope} "
                    f"({employer.percentage:.2f}%)."
                ),
                value=employer.count,
                percentage=employer.percentage,
                evidence=employer.evidence,
                confidence=metric_confidence(
                    analytics,
                    coverage,
                    employer.count,
                ),
                limitations=[
                    "Observed employer concentration is not "
                    "a measure of total market share."
                ],
            )
        )

    for index, title in enumerate(
        demand.title_distribution[:5],
        start=1,
    ):
        metrics.append(
            build_metric(
                evidence_id=(f"{prefix}.demand.title.{index:03d}"),
                category="demand",
                kind="title_frequency",
                label=title.label,
                statement=(
                    f"The title '{title.label}' occurs in "
                    f"{title.count} of "
                    f"{title.evidence.denominator} "
                    f"postings in the {scope} "
                    f"({title.percentage:.2f}%)."
                ),
                value=title.count,
                percentage=title.percentage,
                evidence=title.evidence,
                confidence=metric_confidence(
                    analytics,
                    coverage,
                    title.count,
                ),
            )
        )

    # Recency evidence uses the exact posting IDs from
    # the existing age buckets.
    recent_ids = []

    for bucket in demand.recency.buckets:
        if bucket.maximum_age_days is not None and bucket.maximum_age_days <= 6:
            recent_ids.extend(bucket.evidence.posting_ids)

    recent_count = demand.recency.posted_last_7_days

    if len(set(recent_ids)) != recent_count:
        raise ValueError("Seven-day recency evidence does not reconcile.")

    recent_reference = create_reference(
        metric_id=f"{prefix}.demand.recent7",
        cohort=prefix,
        posting_ids=recent_ids,
        denominator=total,
        methodology=(
            "Confirmed postings with a known age of "
            "zero to six completed days at the analytical "
            "reference time."
        ),
    )

    known_date_rate = 100.0 * demand.recency.known_dates / total if total else 0.0

    metrics.append(
        build_metric(
            evidence_id=f"{prefix}.demand.recent7",
            category="demand",
            kind="recent_postings",
            label="Postings from the last seven days",
            statement=(
                f"{recent_count} of {total} postings in "
                f"the {scope} were dated within the last "
                f"seven days; {demand.recency.known_dates} "
                "postings had usable dates."
            ),
            value=recent_count,
            evidence=recent_reference,
            confidence=metric_confidence(
                analytics,
                coverage,
                recent_count,
                assessment_coverage=known_date_rate,
            ),
            limitations=demand.recency.evidence.limitations,
        )
    )

    return metrics


def build_compensation_metrics(
    analytics: CohortAnalytics,
    confidence: CohortConfidence,
    coverage: str,
) -> list[EvidenceMetric]:
    salary = analytics.compensation

    prefix = analytics.cohort
    scope = cohort_label(prefix)

    total = salary.total_postings
    disclosed = salary.disclosed_salary_count

    disclosure_statement = (
        f"Salary information marked as non-predicted by the "
        f"data provider was available in {disclosed} of {total} "
        f"postings in the {scope} "
        f"({salary.disclosure_rate:.2f}%); provider-reported "
        "employer provenance is not independently verified."
        if total
        else (f"Salary disclosure could not be measured because the {scope} is empty.")
    )

    metrics = [
        build_metric(
            evidence_id=(f"{prefix}.compensation.disclosure"),
            category="compensation",
            kind="salary_disclosure",
            label="Salary disclosure rate",
            statement=disclosure_statement,
            value=disclosed,
            percentage=(salary.disclosure_rate if total else None),
            evidence=salary.disclosure_evidence,
            confidence=metric_confidence(
                analytics,
                coverage,
                disclosed,
                compensation=True,
            ),
            limitations=salary.limitations,
        )
    ]

    distribution = salary.distribution

    if distribution is None:
        reference = create_reference(
            metric_id=(f"{prefix}.compensation.unavailable"),
            cohort=prefix,
            posting_ids=[],
            denominator=total,
            methodology=(
                "No usable employer-disclosed salary "
                "observations satisfying currency, period "
                "and provenance requirements."
            ),
        )

        metrics.append(
            build_metric(
                evidence_id=(f"{prefix}.compensation.unavailable"),
                category="compensation",
                kind="salary_unavailable",
                label="Salary benchmark unavailable",
                statement=(
                    f"A defensible salary benchmark is "
                    f"unavailable for the {scope}; "
                    f"{salary.usable_salary_count} usable "
                    "salary observations were retained."
                ),
                evidence=reference,
                confidence=confidence.compensation,
                limitations=salary.limitations,
            )
        )

        return metrics

    currency = distribution.currency

    if distribution.sample_size == 1:
        metrics.append(
            build_metric(
                evidence_id=f"{prefix}.compensation.benchmark",
                category="compensation",
                kind="salary_distribution",
                label="Single observed annual salary midpoint",
                statement=(
                    f"One usable salary observation in the {scope} "
                    f"reports an annual advertised salary midpoint "
                    f"of {currency} "
                    f"{format_amount(distribution.median)}. This is "
                    "a single observed advertisement, not a "
                    "reliable market salary range."
                ),
                value=distribution.median,
                currency=currency,
                period=distribution.period,
                lower_bound=distribution.first_quartile,
                upper_bound=distribution.third_quartile,
                evidence=distribution.evidence,
                confidence=confidence.compensation,
                limitations=salary.limitations
                + [
                    "Identical quartile values from a single "
                    "observation are mathematically valid "
                    "descriptive statistics, not a reliable "
                    "market salary range.",
                    "Additional compensation evidence is required "
                    "before publishing a salary band.",
                ],
            )
        )

        return metrics

    metrics.append(
        build_metric(
            evidence_id=f"{prefix}.compensation.benchmark",
            category="compensation",
            kind="salary_distribution",
            label="Annual salary midpoint distribution",
            statement=(
                f"Across {distribution.sample_size} usable "
                f"salary observations in the {scope}, "
                f"the median annual advertised salary "
                f"midpoint is {currency} "
                f"{format_amount(distribution.median)}, "
                f"with a middle-50% interval of "
                f"{currency} "
                f"{format_amount(distribution.first_quartile)}"
                f" to "
                f"{format_amount(distribution.third_quartile)}."
            ),
            value=distribution.median,
            currency=currency,
            period=distribution.period,
            lower_bound=distribution.first_quartile,
            upper_bound=distribution.third_quartile,
            evidence=distribution.evidence,
            confidence=confidence.compensation,
            limitations=salary.limitations,
        )
    )

    return metrics


def build_skill_metrics(
    skills: SkillsIntelligence,
    confidence: CohortConfidence,
) -> list[EvidenceMetric]:
    prefix = skills.cohort
    scope = cohort_label(prefix)

    metrics = []

    for index, frequency in enumerate(
        skills.frequencies[:20],
        start=1,
    ):
        metric_id = f"{prefix}.skills.{index:03d}"

        reference = create_reference(
            metric_id=metric_id,
            cohort=prefix,
            posting_ids=frequency.posting_ids,
            denominator=skills.completed_assessments,
            methodology=(
                "Canonical skill mentions counted once "
                "per successfully assessed posting."
            ),
            limitations=skills.limitations,
        )

        metrics.append(
            build_metric(
                evidence_id=metric_id,
                category="skills",
                kind="skill_frequency",
                label=frequency.canonical_name,
                statement=(
                    f"{frequency.canonical_name} was "
                    f"observed in {frequency.posting_count} "
                    f"of {skills.completed_assessments} "
                    f"successfully assessed postings in "
                    f"the {scope} "
                    f"({frequency.frequency_percentage:.2f}%); "
                    f"{frequency.required_count} were "
                    f"classified as required and "
                    f"{frequency.preferred_count} as preferred."
                ),
                value=frequency.posting_count,
                percentage=frequency.frequency_percentage,
                competency_category=frequency.category,
                evidence=reference,
                confidence=confidence.skill_metrics[frequency.canonical_name],
                limitations=[
                    "Observed mentions do not necessarily "
                    "establish mandatory hiring requirements."
                ],
            )
        )

    if not metrics:
        reference = create_reference(
            metric_id=f"{prefix}.skills.unavailable",
            cohort=prefix,
            posting_ids=[],
            denominator=skills.completed_assessments,
            methodology=(
                "No verified skill mentions were retained "
                "from successfully assessed posting text."
            ),
        )

        metrics.append(
            build_metric(
                evidence_id=f"{prefix}.skills.unavailable",
                category="skills",
                kind="skill_unavailable",
                label="Verified skill evidence unavailable",
                statement=(
                    f"No verified skill mentions were "
                    f"available from "
                    f"{skills.completed_assessments} "
                    f"successfully assessed postings in "
                    f"the {scope}."
                ),
                evidence=reference,
                confidence=ConfidenceAssessment(
                    level="Low",
                    supporting_postings=0,
                    reasons=["No verified competency evidence."],
                ),
                limitations=skills.limitations
                + [
                    "Missing mentions do not establish "
                    "that a competency is unnecessary."
                ],
            )
        )

    return metrics


def build_evidence_catalog(
    intelligence: MarketIntelligence,
) -> EvidenceCatalog:
    market = intelligence.market
    context = market.context

    pairs = (
        (
            market.exact_match,
            intelligence.exact_match_skills,
            intelligence.exact_match_confidence,
        ),
        (
            market.occupational,
            intelligence.occupational_skills,
            intelligence.occupational_confidence,
        ),
    )

    metrics = []

    for analytics, skills, confidence in pairs:
        metrics.extend(
            build_demand_metrics(
                analytics,
                confidence,
                context.coverage,
            )
        )

        metrics.extend(
            build_compensation_metrics(
                analytics,
                confidence,
                context.coverage,
            )
        )

        metrics.extend(
            build_skill_metrics(
                skills,
                confidence,
            )
        )

    return EvidenceCatalog(
        role=context.role,
        location=context.location,
        country_code=context.country_code,
        reference_time=context.reference_time,
        coverage=context.coverage,
        exact_match_count=(market.exact_match.demand.posting_count),
        occupational_count=(market.occupational.demand.posting_count),
        metrics=metrics,
        limitations=deduplicate_text(
            market.limitations + intelligence.limitations + context.retrieval_warnings
        ),
    )
