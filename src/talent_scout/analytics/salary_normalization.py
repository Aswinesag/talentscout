from __future__ import annotations

import math
import re
from dataclasses import dataclass

from talent_scout.schemas.compensation import (
    NormalizedSalary,
    SalaryExclusionReason,
)
from talent_scout.schemas.posting import JobPosting

ANNUALIZATION_FACTORS = {
    "annual": 1.0,
    "monthly": 12.0,
    "weekly": 52.0,
    "daily": 260.0,
    "hourly": 2080.0,
}


@dataclass(frozen=True, slots=True)
class SalaryNormalizationResult:
    salary: NormalizedSalary | None

    exclusion_reason: SalaryExclusionReason | None

    def __post_init__(self):
        if (self.salary is None) == (self.exclusion_reason is None):
            raise ValueError(
                "Normalization must return either a salary or an exclusion reason."
            )


def exclude(
    reason: SalaryExclusionReason,
) -> SalaryNormalizationResult:
    return SalaryNormalizationResult(
        salary=None,
        exclusion_reason=reason,
    )


def has_salary(posting: JobPosting) -> bool:
    return posting.salary_min is not None or posting.salary_max is not None


def normalize_currency(
    currency: str | None,
) -> str | None:
    if not currency:
        return None

    normalized = currency.strip().upper()

    if not re.fullmatch(
        r"[A-Z]{3}",
        normalized,
    ):
        return None

    return normalized


def is_valid_amount(
    value: float | None,
) -> bool:
    if value is None:
        return True

    return math.isfinite(value) and value > 0


def is_full_time(
    contract_time: str | None,
) -> bool:
    if not contract_time:
        return False

    normalized = re.sub(
        r"[\s-]+",
        "_",
        contract_time.strip().casefold(),
    )

    return normalized in {
        "full_time",
        "fulltime",
    }


def normalize_salary(
    posting: JobPosting,
    target_currency: str | None = None,
) -> SalaryNormalizationResult:
    """
    Normalize one disclosed salary to annual values.

    Predicted salaries and salaries of unknown provenance
    are excluded from compensation benchmarks.
    """

    if not has_salary(posting):
        return exclude("missing_salary")

    if posting.salary_is_predicted is True:
        return exclude("predicted_salary")

    if posting.salary_is_predicted is None:
        return exclude("unknown_salary_provenance")

    lower = posting.salary_min

    upper = posting.salary_max

    if not (is_valid_amount(lower) and is_valid_amount(upper)):
        return exclude("invalid_salary")

    if lower is not None and upper is not None and lower > upper:
        return exclude("invalid_salary")

    currency = normalize_currency(posting.salary_currency)

    if currency is None:
        return exclude("unknown_currency")

    if target_currency is not None:
        normalized_target = normalize_currency(target_currency)

        if normalized_target is None:
            raise ValueError("Invalid target currency.")

        if currency != normalized_target:
            return exclude("currency_mismatch")

    period = posting.salary_period

    factor = ANNUALIZATION_FACTORS.get(period)

    if factor is None:
        return exclude("unknown_period")

    assumptions = []

    if period != "annual":
        if not is_full_time(posting.contract_time):
            return exclude("unsupported_annualization")

        assumptions.append(
            f"Converted {period} salary to annual using factor {factor:g}."
        )

    if period == "hourly":
        assumptions.append("Assumed 40 paid hours per week and 52 weeks per year.")

    elif period == "daily":
        assumptions.append("Assumed 260 paid working days per year.")

    single_bound = lower is None or upper is None

    if lower is None:
        lower = upper

    if upper is None:
        upper = lower

    if lower is None or upper is None:
        return exclude("missing_salary")

    if single_bound:
        assumptions.append(
            "Only one salary bound was available; used it as a point estimate."
        )

    annual_lower = lower * factor

    annual_upper = upper * factor

    annual_midpoint = annual_lower / 2 + annual_upper / 2

    if not all(
        math.isfinite(value) and value > 0
        for value in (
            annual_lower,
            annual_upper,
            annual_midpoint,
        )
    ):
        return exclude("invalid_salary")

    if posting.source == "adzuna":
        assumptions.append(
            "Adzuna salary period and currency "
            "follow the normalized provider fields; "
            "original currency and period metadata "
            "may have been inferred upstream."
        )

    return SalaryNormalizationResult(
        salary=NormalizedSalary(
            posting_id=posting.posting_id,
            currency=currency,
            annual_minimum=annual_lower,
            annual_maximum=annual_upper,
            annual_midpoint=annual_midpoint,
            original_period=period,
            annualization_factor=factor,
            single_bound=single_bound,
            assumptions=assumptions,
        ),
        exclusion_reason=None,
    )
