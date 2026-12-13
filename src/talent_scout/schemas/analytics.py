from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field, model_validator

from talent_scout.schemas.compensation import (
    CompensationAnalytics,
)
from talent_scout.schemas.demand import DemandAnalytics
from talent_scout.schemas.evidence import (
    AnalyticsModel,
    CohortName,
    CoverageStatus,
)


class AnalyticsContext(AnalyticsModel):
    role: str = Field(min_length=1)

    location: str = Field(min_length=1)

    country_code: str = Field(pattern=r"^[a-z]{2}$")

    requested_currency: str | None = None

    lookback_days: int = Field(
        ge=1,
        le=90,
    )

    reference_time: datetime

    coverage: CoverageStatus

    retained_postings: int = Field(ge=0)

    completed_assessments: int = Field(ge=0)

    failed_assessments: int = Field(ge=0)

    pending_assessments: int = Field(ge=0)

    retrieval_warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_context(self):
        total = (
            self.completed_assessments
            + self.failed_assessments
            + self.pending_assessments
        )

        if total != self.retained_postings:
            raise ValueError("Assessment counts do not reconcile.")

        if (
            self.failed_assessments or self.pending_assessments
        ) and self.coverage != "incomplete":
            raise ValueError("Unfinished assessments require incomplete coverage.")

        return self


class CohortAnalytics(AnalyticsModel):
    cohort: CohortName

    demand: DemandAnalytics

    compensation: CompensationAnalytics

    @model_validator(mode="after")
    def validate_cohort(self):
        if not (self.cohort == self.demand.cohort == self.compensation.cohort):
            raise ValueError("Analytics cohort mismatch.")

        if self.demand.posting_count != self.compensation.total_postings:
            raise ValueError("Analytics sample sizes differ.")

        return self


class MarketAnalytics(AnalyticsModel):
    schema_version: Literal["3.0"] = "3.0"

    context: AnalyticsContext

    exact_match: CohortAnalytics

    occupational: CohortAnalytics

    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_market(self):
        if self.exact_match.cohort != "exact_match":
            raise ValueError("Invalid exact-match cohort.")

        if self.occupational.cohort != "occupational":
            raise ValueError("Invalid occupational cohort.")

        exact_ids = set(self.exact_match.demand.evidence.posting_ids)

        occupational_ids = set(self.occupational.demand.evidence.posting_ids)

        if not exact_ids.issubset(occupational_ids):
            raise ValueError(
                "Exact-match cohort must be a subset of the occupational cohort."
            )

        if len(occupational_ids) > self.context.completed_assessments:
            raise ValueError("Cohort exceeds completed assessments.")

        return self
