from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from talent_scout.analytics.confidence import ConfidenceLevel

HiringOutlook = Literal[
    "Favourable",
    "Competitive",
    "Hard to fill",
]


class OutlookAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outlook: HiringOutlook
    confidence: ConfidenceLevel
    reason: str
    supporting_postings: int = Field(ge=0)

    methodology: str = (
        "Posting-based hiring heuristic; candidate supply is not measured."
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
) -> OutlookAssessment:
    if not 0 <= exact_count <= occupational_count:
        raise ValueError("Invalid cohort counts.")

    if not 0 <= recent_count <= exact_count:
        raise ValueError("Invalid recent posting count.")

    if not 0 <= unique_employers <= exact_count:
        raise ValueError("Invalid employer count.")

    if minimum_postings < 1:
        raise ValueError("Invalid minimum posting threshold.")

    if (
        coverage in {"empty", "incomplete", "limited"}
        or confidence == "Low"
        or occupational_count < minimum_postings
    ):
        return OutlookAssessment(
            outlook="Competitive",
            confidence="Low",
            reason=(
                "Available posting evidence is insufficient "
                "to establish a favourable or hard-to-fill market."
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

    if (
        exact_count >= 30
        and unique_employers >= 5
        and recent_count / exact_count >= 0.50
    ):
        return OutlookAssessment(
            outlook="Competitive",
            confidence=confidence,
            reason=(
                "Numerous recent vacancies across multiple "
                "employers suggest active competition for talent."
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
