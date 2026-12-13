from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from talent_scout.schemas.evidence import (
    AnalyticsModel,
    CohortName,
    EvidenceReference,
)

SalaryExclusionReason = Literal[
    "missing_salary",
    "predicted_salary",
    "unknown_salary_provenance",
    "invalid_salary",
    "unknown_currency",
    "currency_mismatch",
    "unknown_period",
    "unsupported_annualization",
]


class NormalizedSalary(AnalyticsModel):
    posting_id: str

    currency: str = Field(pattern=r"^[A-Z]{3}$")

    annual_minimum: float = Field(gt=0)

    annual_maximum: float = Field(gt=0)

    annual_midpoint: float = Field(gt=0)

    original_period: str

    annualization_factor: float = Field(gt=0)

    single_bound: bool = False

    assumptions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_range(self):
        if not (self.annual_minimum <= self.annual_midpoint <= self.annual_maximum):
            raise ValueError("Invalid normalized salary range.")

        return self


class SalaryExclusion(AnalyticsModel):
    posting_id: str

    reason: SalaryExclusionReason


class SalaryDistribution(AnalyticsModel):
    currency: str = Field(pattern=r"^[A-Z]{3}$")

    period: Literal["annual"] = "annual"

    sample_size: int = Field(ge=1)

    minimum: float = Field(gt=0)

    first_quartile: float = Field(gt=0)

    median: float = Field(gt=0)

    third_quartile: float = Field(gt=0)

    maximum: float = Field(gt=0)

    mean: float = Field(gt=0)

    evidence: EvidenceReference

    @model_validator(mode="after")
    def validate_distribution(self):
        if not (
            self.minimum
            <= self.first_quartile
            <= self.median
            <= self.third_quartile
            <= self.maximum
        ):
            raise ValueError("Salary quantiles are inconsistent.")

        if not (self.minimum <= self.mean <= self.maximum):
            raise ValueError("Salary mean is outside the sample.")

        if self.sample_size != (self.evidence.supporting_posting_count):
            raise ValueError("Salary sample and evidence differ.")

        return self


class CompensationAnalytics(AnalyticsModel):
    cohort: CohortName

    total_postings: int = Field(ge=0)

    postings_with_salary: int = Field(ge=0)

    disclosed_salary_count: int = Field(ge=0)

    predicted_salary_count: int = Field(ge=0)

    unknown_provenance_count: int = Field(ge=0)

    missing_salary_count: int = Field(ge=0)

    disclosure_rate: float = Field(
        ge=0,
        le=100,
    )

    usable_salary_count: int = Field(ge=0)

    usable_salary_rate: float = Field(
        ge=0,
        le=100,
    )

    requested_currency: str | None = None

    selected_currency: str | None = None

    distribution: SalaryDistribution | None = None

    normalized_salaries: list[NormalizedSalary] = Field(default_factory=list)

    exclusions: list[SalaryExclusion] = Field(default_factory=list)

    disclosure_evidence: EvidenceReference

    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_compensation(self):
        if self.postings_with_salary + self.missing_salary_count != self.total_postings:
            raise ValueError("Salary availability counts differ.")

        if (
            self.disclosed_salary_count
            + self.predicted_salary_count
            + self.unknown_provenance_count
            != self.postings_with_salary
        ):
            raise ValueError("Salary provenance counts differ.")

        if self.usable_salary_count > self.disclosed_salary_count:
            raise ValueError("Usable salaries exceed disclosed salaries.")

        if self.usable_salary_count != len(self.normalized_salaries):
            raise ValueError("Normalized salary count mismatch.")

        if self.usable_salary_count + len(self.exclusions) != self.total_postings:
            raise ValueError("Salary inclusion counts do not reconcile.")

        included_ids = [item.posting_id for item in self.normalized_salaries]

        excluded_ids = [item.posting_id for item in self.exclusions]

        all_ids = included_ids + excluded_ids

        if len(set(all_ids)) != len(all_ids):
            raise ValueError("Duplicate salary assessment IDs.")

        if self.usable_salary_count == 0:
            if self.distribution is not None:
                raise ValueError("Empty salary sample has a distribution.")

        elif self.distribution is None:
            raise ValueError("Usable salaries require a distribution.")

        if self.distribution is not None:
            if self.distribution.sample_size != self.usable_salary_count:
                raise ValueError("Distribution sample size mismatch.")

            if self.distribution.currency != self.selected_currency:
                raise ValueError("Distribution currency mismatch.")

        if any(
            salary.currency != self.selected_currency
            for salary in self.normalized_salaries
        ):
            raise ValueError("Mixed currencies in salary sample.")

        expected_disclosure = (
            round(
                self.disclosed_salary_count / self.total_postings * 100,
                2,
            )
            if self.total_postings
            else 0.0
        )

        expected_usable = (
            round(
                self.usable_salary_count / self.total_postings * 100,
                2,
            )
            if self.total_postings
            else 0.0
        )

        if abs(self.disclosure_rate - expected_disclosure) > 0.005:
            raise ValueError("Invalid salary disclosure rate.")

        if abs(self.usable_salary_rate - expected_usable) > 0.005:
            raise ValueError("Invalid usable salary rate.")

        if self.disclosure_evidence.denominator != self.total_postings:
            raise ValueError("Disclosure denominator mismatch.")

        if (
            self.disclosure_evidence.supporting_posting_count
            != self.disclosed_salary_count
        ):
            raise ValueError("Disclosure evidence count mismatch.")

        return self
