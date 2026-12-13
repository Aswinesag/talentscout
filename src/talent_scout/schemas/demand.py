from __future__ import annotations

from datetime import datetime

from pydantic import Field, model_validator

from talent_scout.schemas.evidence import (
    AnalyticsModel,
    CohortName,
    EvidenceReference,
    FrequencyMetric,
)


class RecencyBucket(AnalyticsModel):
    label: str

    minimum_age_days: int = Field(ge=0)

    maximum_age_days: int | None = Field(
        default=None,
        ge=0,
    )

    count: int = Field(ge=0)

    percentage: float = Field(
        ge=0,
        le=100,
    )

    evidence: EvidenceReference

    @model_validator(mode="after")
    def validate_bucket(self):
        if (
            self.maximum_age_days is not None
            and self.maximum_age_days < self.minimum_age_days
        ):
            raise ValueError("Invalid recency interval.")

        if self.count != (self.evidence.supporting_posting_count):
            raise ValueError("Recency count and evidence differ.")

        return self


class RecencyStatistics(AnalyticsModel):
    reference_time: datetime

    known_dates: int = Field(ge=0)

    missing_dates: int = Field(ge=0)

    future_dates: int = Field(ge=0)

    median_age_days: float | None = Field(
        default=None,
        ge=0,
    )

    posted_last_7_days: int = Field(ge=0)

    posted_last_30_days: int = Field(ge=0)

    buckets: list[RecencyBucket]

    evidence: EvidenceReference

    @model_validator(mode="after")
    def validate_recency(self):
        total = self.known_dates + self.missing_dates + self.future_dates

        if total != self.evidence.denominator:
            raise ValueError("Recency counts do not reconcile.")

        if sum(bucket.count for bucket in self.buckets) != self.known_dates:
            raise ValueError("Recency buckets do not reconcile.")

        if not (
            self.posted_last_7_days <= self.posted_last_30_days <= self.known_dates
        ):
            raise ValueError("Invalid recent-posting counts.")

        return self


class DemandAnalytics(AnalyticsModel):
    cohort: CohortName

    posting_count: int = Field(ge=0)

    unique_employers: int = Field(ge=0)

    postings_with_known_employer: int = Field(ge=0)

    postings_with_unknown_employer: int = Field(ge=0)

    top_employers: list[FrequencyMetric]

    title_distribution: list[FrequencyMetric]

    largest_employer_share: float | None = Field(
        default=None,
        ge=0,
        le=100,
    )

    recency: RecencyStatistics

    evidence: EvidenceReference

    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_demand(self):
        if (
            self.postings_with_known_employer + self.postings_with_unknown_employer
            != self.posting_count
        ):
            raise ValueError("Employer counts do not reconcile.")

        if self.unique_employers > self.postings_with_known_employer:
            raise ValueError("Unique employer count is invalid.")

        if self.evidence.denominator != self.posting_count:
            raise ValueError("Demand evidence denominator mismatch.")

        if self.evidence.supporting_posting_count != self.posting_count:
            raise ValueError("Demand evidence does not cover cohort.")

        if self.recency.evidence.denominator != self.posting_count:
            raise ValueError("Recency denominator mismatch.")

        return self
