from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field, model_validator

from talent_scout.schemas.evidence import (
    AnalyticsModel,
    CohortName,
    ConfidenceLevel,
    CoverageStatus,
)

EvidenceCategory = Literal[
    "demand",
    "compensation",
    "skills",
]

MetricKind = Literal[
    "posting_count",
    "employer_count",
    "employer_frequency",
    "title_frequency",
    "recent_postings",
    "salary_disclosure",
    "salary_distribution",
    "salary_unavailable",
    "skill_frequency",
    "skill_unavailable",
]

HiringOutlook = Literal[
    "Favourable",
    "Competitive",
    "Hard to fill",
]


class EvidenceMetric(AnalyticsModel):
    evidence_id: str = Field(min_length=1)

    category: EvidenceCategory
    kind: MetricKind
    cohort: CohortName

    label: str = Field(min_length=1)
    statement: str = Field(min_length=1)

    value: int | float | None = None
    percentage: float | None = Field(
        default=None,
        ge=0,
        le=100,
    )

    currency: str | None = None
    period: str | None = None

    lower_bound: float | None = None
    upper_bound: float | None = None

    supporting_posting_count: int = Field(ge=0)
    denominator: int = Field(ge=0)

    posting_ids: list[str]

    confidence: ConfidenceLevel
    confidence_reasons: list[str]

    competency_category: str | None = None

    methodology: str = Field(min_length=1)
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_metric(self):
        if len(self.posting_ids) != len(set(self.posting_ids)):
            raise ValueError("Duplicate evidence posting IDs.")

        if len(self.posting_ids) != self.supporting_posting_count:
            raise ValueError("Evidence count mismatch.")

        if self.supporting_posting_count > self.denominator:
            raise ValueError("Evidence exceeds denominator.")

        if self.kind == "salary_distribution":
            if (
                self.currency is None
                or self.period != "annual"
                or self.value is None
                or self.lower_bound is None
                or self.upper_bound is None
            ):
                raise ValueError("Incomplete salary distribution.")

            if not (0 < self.lower_bound <= self.value <= self.upper_bound):
                raise ValueError("Invalid salary distribution.")

        return self


class EvidenceCatalog(AnalyticsModel):
    schema_version: Literal["4.0"] = "4.0"

    role: str
    location: str
    country_code: str
    reference_time: datetime
    coverage: CoverageStatus

    exact_match_count: int = Field(ge=0)
    occupational_count: int = Field(ge=0)

    metrics: list[EvidenceMetric]

    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_catalog(self):
        ids = [metric.evidence_id for metric in self.metrics]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate evidence identifiers.")

        if self.exact_match_count > self.occupational_count:
            raise ValueError("Invalid analytical cohort sizes.")

        for metric in self.metrics:
            cohort_size = (
                self.exact_match_count
                if metric.cohort == "exact_match"
                else self.occupational_count
            )

            if metric.denominator > cohort_size:
                raise ValueError("Metric denominator exceeds cohort.")

        return self


class BriefSelection(AnalyticsModel):
    """
    LLM output contract.

    The model selects evidence IDs only.
    It cannot author numerical facts or confidence scores.
    """

    summary_evidence_ids: list[str] = Field(
        min_length=2,
        max_length=3,
    )

    demand_evidence_ids: list[str] = Field(
        min_length=1,
        max_length=6,
    )

    compensation_evidence_ids: list[str] = Field(
        min_length=1,
        max_length=2,
    )

    skill_evidence_ids: list[str] = Field(
        min_length=1,
        max_length=5,
    )


class BriefInsight(AnalyticsModel):
    insight_id: str

    category: EvidenceCategory
    cohort: CohortName

    statement: str

    confidence: ConfidenceLevel
    supporting_posting_count: int = Field(ge=0)
    denominator: int = Field(ge=0)

    evidence_id: str
    posting_ids: list[str]

    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_insight(self):
        if len(set(self.posting_ids)) != len(self.posting_ids):
            raise ValueError("Duplicate insight posting IDs.")

        if len(self.posting_ids) != self.supporting_posting_count:
            raise ValueError("Insight evidence count mismatch.")

        if self.supporting_posting_count > self.denominator:
            raise ValueError("Invalid insight denominator.")

        return self


class BriefNarrative(AnalyticsModel):
    """
    Verified Phase 4A-4C output.

    Recommendations and run notes are added in Phase 4D.
    """

    executive_summary: list[str] = Field(
        min_length=2,
        max_length=3,
    )

    summary_evidence_ids: list[str] = Field(
        min_length=2,
        max_length=3,
    )

    demand_insights: list[BriefInsight]
    compensation_insights: list[BriefInsight]
    skill_insights: list[BriefInsight]

    synthesis_method: Literal[
        "llm_verified",
        "deterministic_fallback",
    ]

    @model_validator(mode="after")
    def validate_summary(self):
        if len(self.executive_summary) != len(self.summary_evidence_ids):
            raise ValueError("Summary evidence count mismatch.")

        return self


class HiringRecommendation(AnalyticsModel):
    recommendation_type: Literal[
        "title",
        "compensation",
        "skills",
        "search_strategy",
    ]

    recommendation: str
    rationale: str

    confidence: ConfidenceLevel
    supporting_posting_count: int = Field(ge=0)

    evidence_ids: list[str]
    limitations: list[str] = Field(default_factory=list)


class BriefOutlook(AnalyticsModel):
    classification: HiringOutlook
    reason: str
    confidence: ConfidenceLevel
    supporting_posting_count: int = Field(ge=0)
    methodology: str
    limitations: list[str] = Field(default_factory=list)


class BriefClarification(AnalyticsModel):
    question: str
    answer: str


class BriefRunNotes(AnalyticsModel):
    thread_id: str

    original_request: str

    clarifications: list[BriefClarification]

    assumptions: list[str]
    warnings: list[str]

    raw_postings_received: int = Field(ge=0)
    retained_postings: int = Field(ge=0)
    relevant_postings: int = Field(ge=0)
    occupational_postings: int = Field(ge=0)

    completed_assessments: int = Field(ge=0)
    failed_assessments: int = Field(ge=0)
    pending_assessments: int = Field(ge=0)

    broadening_attempts: int = Field(ge=0, le=2)
    lookback_days: int = Field(ge=1, le=90)

    coverage: CoverageStatus

    @model_validator(mode="after")
    def validate_counts(self):
        if not (
            self.relevant_postings
            <= self.occupational_postings
            <= self.retained_postings
            <= self.raw_postings_received
        ):
            raise ValueError("Invalid retrieval count hierarchy.")

        assessed = (
            self.completed_assessments
            + self.failed_assessments
            + self.pending_assessments
        )

        if assessed != self.retained_postings:
            raise ValueError("Assessment counts do not reconcile.")

        # Confirmed exact-match postings are a subset of the
        # postings whose relevance assessment completed; a
        # confirmed match can never exceed completed assessments.
        if self.relevant_postings > self.completed_assessments:
            raise ValueError("Confirmed matches exceed completed assessments.")

        return self


class HiringBrief(AnalyticsModel):
    schema_version: Literal["4.0"] = "4.0"

    role: str
    location: str
    country_code: str

    generated_at: datetime

    narrative: BriefNarrative

    recommendations: list[HiringRecommendation]

    hiring_outlook: BriefOutlook

    run_notes: BriefRunNotes

    limitations: list[str]

    @model_validator(mode="after")
    def validate_recommendations(self):
        required = {
            "title",
            "compensation",
            "skills",
        }

        actual = {item.recommendation_type for item in self.recommendations}

        if not required.issubset(actual):
            raise ValueError("Required hiring recommendations are missing.")

        return self
