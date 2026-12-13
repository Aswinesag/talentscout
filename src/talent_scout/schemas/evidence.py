from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

CohortName = Literal[
    "exact_match",
    "occupational",
]

ConfidenceLevel = Literal[
    "High",
    "Medium",
    "Low",
]

CoverageStatus = Literal[
    "target_met",
    "sufficient",
    "limited",
    "empty",
    "incomplete",
]


class AnalyticsModel(BaseModel):
    """Common validation contract for analytical outputs."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class EvidenceReference(AnalyticsModel):
    """Traceable evidence supporting an analytical metric."""

    metric_id: str = Field(min_length=1)

    cohort: CohortName

    posting_ids: list[str] = Field(default_factory=list)

    supporting_posting_count: int = Field(ge=0)

    denominator: int = Field(ge=0)

    methodology: str = Field(min_length=1)

    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_evidence(self):
        if len(set(self.posting_ids)) != len(self.posting_ids):
            raise ValueError("Evidence posting IDs must be unique.")

        if self.supporting_posting_count != len(self.posting_ids):
            raise ValueError("Supporting count must match posting IDs.")

        if self.supporting_posting_count > self.denominator:
            raise ValueError("Supporting count exceeds denominator.")

        return self


class FrequencyMetric(AnalyticsModel):
    """Frequency of an entity within an analytical sample."""

    label: str = Field(min_length=1)

    count: int = Field(ge=1)

    percentage: float = Field(
        ge=0,
        le=100,
    )

    evidence: EvidenceReference

    @model_validator(mode="after")
    def validate_frequency(self):
        if self.count != (self.evidence.supporting_posting_count):
            raise ValueError("Frequency and evidence counts differ.")

        if self.evidence.denominator == 0:
            raise ValueError("Frequency denominator cannot be zero.")

        expected = round(
            self.count / self.evidence.denominator * 100,
            2,
        )

        if abs(self.percentage - expected) > 0.005:
            raise ValueError("Frequency percentage is inconsistent.")

        return self
