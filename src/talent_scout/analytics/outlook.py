from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from talent_scout.analytics.confidence import ConfidenceLevel

HiringOutlook = Literal[
    "Favourable",
    "Competitive",
    "Hard to fill",
]


OUTLOOK_METHODOLOGY = (
    "Posting-based hiring outlook for the employer. Decision "
    "rules use observed posting volume, exact-match alignment, "
    "employer diversity, posting recency and constraint fit. "
    "Observed postings measure hiring activity, not candidate "
    "supply."
)

OUTLOOK_LIMITATIONS = (
    "Job advertisements measure observed hiring activity, not "
    "candidate availability, applicant competition, actual "
    "time-to-fill or hiring difficulty.",
    "This classification is a provisional posting-based "
    "heuristic, not a statistically validated prediction.",
)


class OutlookAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outlook: HiringOutlook
    confidence: ConfidenceLevel
    reason: str
    supporting_postings: int = Field(ge=0)

    methodology: str = OUTLOOK_METHODOLOGY

    limitations: list[str] = Field(
        default_factory=lambda: list(OUTLOOK_LIMITATIONS),
    )


def classify_outlook(
    *,
    exact_count: int,
    occupational_count: int,
    unique_employers: int,
    recent_count: int,
    coverage: str,
    minimum_postings: int,
    has_mandatory_constraints: bool,
    confidence: ConfidenceLevel,
    employer_concentration: float | None = None,
    assessment_completeness: float = 100.0,
) -> OutlookAssessment:
    """
    Deterministic three-class posting-based hiring outlook.

    Decision rules, evaluated in order:

    1. Insufficient evidence (empty, incomplete or limited
       retrieval coverage, Low evidence confidence, an
       occupational sample below the configured minimum, or
       assessment completeness below 95%) yields Competitive
       with Low confidence and an explicitly inconclusive
       reason. Zero retrieved postings is insufficient
       evidence, never Hard to fill, and never Favourable.
    2. Hard to fill: mandatory hiring constraints combined
       with a reasonably sized occupational sample in which
       at most 20% of postings satisfy the constraints,
       indicating restrictive requirements with low
       exact-match availability.
    3. Competitive: substantial observed hiring activity
       (30+ exact postings across 5+ employers with at least
       half published in the last seven days).
    4. Favourable: sufficiently complete and representative
       observed sample, broad role alignment (40%+ exact-match
       share, 5+ confirmed postings), more than one observed
       employer, ongoing recent activity (25%+ published in
       the last seven days), no dominant single employer and
       at least Medium evidence confidence.
    5. Anything else remains Competitive with Low confidence.
    """

    if not 0 <= exact_count <= occupational_count:
        raise ValueError("Invalid cohort counts.")

    if not 0 <= recent_count <= exact_count:
        raise ValueError("Invalid recent posting count.")

    if not 0 <= unique_employers <= exact_count:
        raise ValueError("Invalid employer count.")

    if minimum_postings < 1:
        raise ValueError("Invalid minimum posting threshold.")

    if not 0 <= assessment_completeness <= 100:
        raise ValueError("Invalid assessment completeness.")

    if employer_concentration is not None and not (0 <= employer_concentration <= 100):
        raise ValueError("Invalid employer concentration.")

    if (
        coverage in {"empty", "incomplete", "limited"}
        or confidence == "Low"
        or occupational_count < minimum_postings
        or assessment_completeness < 95
    ):
        return OutlookAssessment(
            outlook="Competitive",
            confidence="Low",
            reason=(
                "Available posting evidence is insufficient "
                "to establish a favourable or hard-to-fill "
                "market; the classification is inconclusive."
            ),
            supporting_postings=exact_count,
        )

    fit_rate = exact_count / occupational_count

    if has_mandatory_constraints and occupational_count >= 30 and fit_rate <= 0.20:
        return OutlookAssessment(
            outlook="Hard to fill",
            confidence="Low",
            reason=(
                "Few observed occupational vacancies match "
                "the requested constraints, suggesting possible "
                "hiring friction."
            ),
            supporting_postings=occupational_count,
        )

    recent_share = recent_count / exact_count if exact_count else 0.0

    if exact_count >= 30 and unique_employers >= 5 and recent_share >= 0.50:
        return OutlookAssessment(
            outlook="Competitive",
            confidence=confidence,
            reason=(
                "Numerous recent vacancies across multiple "
                "employers suggest active competition for talent."
            ),
            supporting_postings=exact_count,
        )

    if (
        fit_rate >= 0.40
        and exact_count >= 5
        and unique_employers >= 2
        and recent_share >= 0.25
        and (employer_concentration is None or employer_concentration < 50)
        and confidence in {"Medium", "High"}
    ):
        return OutlookAssessment(
            outlook="Favourable",
            confidence=confidence,
            reason=(
                "The observed sample is broad and recent, "
                "aligns strongly with the requested role and "
                "shows limited competing-employer pressure."
            ),
            supporting_postings=exact_count,
        )

    return OutlookAssessment(
        outlook="Competitive",
        confidence="Low",
        reason=(
            "Observed demand does not establish candidate "
            "availability or hiring difficulty."
        ),
        supporting_postings=exact_count,
    )
