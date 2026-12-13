from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ConfidenceLevel = Literal["High", "Medium", "Low"]


class ConfidenceAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: ConfidenceLevel
    supporting_postings: int = Field(ge=0)
    reasons: list[str]


def assess_confidence(
    *,
    supporting_postings: int,
    cohort_size: int,
    coverage: str,
    assessment_coverage: float = 100.0,
    employer_concentration: float | None = None,
    compensation: bool = False,
) -> ConfidenceAssessment:
    if not 0 <= supporting_postings <= cohort_size:
        raise ValueError("Invalid supporting posting count.")

    if not 0 <= assessment_coverage <= 100:
        raise ValueError("Invalid assessment coverage.")

    if employer_concentration is not None and not 0 <= employer_concentration <= 100:
        raise ValueError("Invalid employer concentration.")

    reasons: list[str] = []
    level: ConfidenceLevel = "High"

    def downgrade(target: ConfidenceLevel) -> None:
        nonlocal level

        ranking = {
            "Low": 0,
            "Medium": 1,
            "High": 2,
        }

        if ranking[target] < ranking[level]:
            level = target

    if supporting_postings < 10:
        downgrade("Low")
        reasons.append("Fewer than 10 supporting postings.")
    elif supporting_postings < 30:
        downgrade("Medium")
        reasons.append("Fewer than 30 supporting postings.")

    if coverage in {"empty", "incomplete"}:
        downgrade("Low")
        reasons.append("Retrieval evidence is empty or incomplete.")
    elif coverage == "limited":
        downgrade("Medium")
        reasons.append("Retrieval coverage is limited.")
    elif coverage not in {"target_met", "sufficient"}:
        downgrade("Low")
        reasons.append("Retrieval coverage is unknown.")

    if assessment_coverage < 70:
        downgrade("Low")
        reasons.append("Less than 70% assessment coverage.")
    elif assessment_coverage < 95:
        downgrade("Medium")
        reasons.append("Assessment coverage is below 95%.")

    if employer_concentration is None:
        downgrade("Medium")
        reasons.append("Employer concentration is unavailable.")
    elif employer_concentration >= 75:
        downgrade("Low")
        reasons.append("At least 75% of postings come from one employer.")
    elif employer_concentration >= 50:
        downgrade("Medium")
        reasons.append("At least half of postings come from one employer.")

    if compensation:
        usable_rate = 100 * supporting_postings / cohort_size if cohort_size else 0.0

        if usable_rate < 30:
            downgrade("Low")
            reasons.append("Usable salary coverage is below 30%.")
        elif usable_rate < 60:
            downgrade("Medium")
            reasons.append("Usable salary coverage is below 60%.")

    if not reasons:
        reasons.append("Evidence meets configured sample and coverage thresholds.")

    return ConfidenceAssessment(
        level=level,
        supporting_postings=supporting_postings,
        reasons=reasons,
    )
