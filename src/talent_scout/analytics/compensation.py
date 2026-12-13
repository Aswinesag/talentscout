from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from statistics import fmean

from talent_scout.analytics.evidence import (
    build_evidence,
    percentage,
    validate_unique_postings,
)
from talent_scout.analytics.salary_normalization import (
    has_salary,
    normalize_currency,
    normalize_salary,
)
from talent_scout.schemas.compensation import (
    CompensationAnalytics,
    NormalizedSalary,
    SalaryDistribution,
    SalaryExclusion,
)
from talent_scout.schemas.evidence import CohortName
from talent_scout.schemas.posting import JobPosting


def calculate_quantile(
    values: Sequence[float],
    probability: float,
) -> float:
    """Calculate a Type 7 interpolated quantile."""

    if not values:
        raise ValueError("Cannot calculate quantile of empty sample.")

    if not 0 <= probability <= 1:
        raise ValueError("Quantile probability must be in [0, 1].")

    if not all(math.isfinite(value) for value in values):
        raise ValueError("Quantile values must be finite.")

    ordered = sorted(values)

    if len(ordered) == 1:
        return float(ordered[0])

    position = (len(ordered) - 1) * probability

    lower_index = math.floor(position)

    upper_index = math.ceil(position)

    fraction = position - lower_index

    lower = ordered[lower_index]

    upper = ordered[upper_index]

    return float(lower + fraction * (upper - lower))


def select_currency(
    candidates: list[NormalizedSalary],
    requested_currency: str | None,
    preferred_currency: str | None = None,
) -> str | None:
    """
    Select a single currency without conversion.

    Priority:
        1. Explicit user-requested currency.
        2. Preferred country currency if available.
        3. Most frequent usable salary currency.
        4. Alphabetical tie-break.
    """

    if requested_currency is not None:
        currency = normalize_currency(requested_currency)

        if currency is None:
            raise ValueError("Invalid requested salary currency.")

        return currency

    if not candidates:
        return None

    counts = Counter(item.currency for item in candidates)

    preferred = normalize_currency(preferred_currency)

    if preferred in counts:
        return preferred

    return sorted(
        counts,
        key=lambda currency: (
            -counts[currency],
            currency,
        ),
    )[0]


def calculate_distribution(
    salaries: list[NormalizedSalary],
    cohort: CohortName,
    total_postings: int,
) -> SalaryDistribution | None:
    """Calculate statistics over the global salary sample."""

    if not salaries:
        return None

    currencies = {salary.currency for salary in salaries}

    if len(currencies) != 1:
        raise ValueError("Cannot aggregate mixed currencies.")

    posting_ids = [salary.posting_id for salary in salaries]

    if len(set(posting_ids)) != len(posting_ids):
        raise ValueError("Duplicate salary posting IDs.")

    values = [salary.annual_midpoint for salary in salaries]

    currency = next(iter(currencies))

    limitations = [
        "Statistics use one annualized salary midpoint per eligible posting.",
        "The middle 50% range describes observed "
        "salary midpoints, not guaranteed offers.",
    ]

    if len(salaries) < 5:
        limitations.append(
            "Fewer than five usable salaries; benchmark reliability is very limited."
        )

    return SalaryDistribution(
        currency=currency,
        sample_size=len(values),
        minimum=min(values),
        first_quartile=calculate_quantile(
            values,
            0.25,
        ),
        median=calculate_quantile(
            values,
            0.5,
        ),
        third_quartile=calculate_quantile(
            values,
            0.75,
        ),
        maximum=max(values),
        mean=fmean(values),
        evidence=build_evidence(
            metric_id=(f"{cohort}.compensation.distribution"),
            cohort=cohort,
            supporting_ids=posting_ids,
            denominator=total_postings,
            methodology=(
                "Annualized salary midpoint per "
                "disclosed posting; Type 7 quartiles; "
                "single currency; no FX conversion."
            ),
            limitations=limitations,
        ),
    )


def analyze_compensation(
    postings: list[JobPosting],
    cohort: CohortName,
    requested_currency: str | None = None,
    preferred_currency: str | None = None,
) -> CompensationAnalytics:
    """Compute evidence-backed compensation analytics."""

    postings = validate_unique_postings(postings)

    total = len(postings)

    disclosed_ids = []

    predicted_count = 0

    unknown_provenance_count = 0

    missing_count = 0

    candidates: list[NormalizedSalary] = []

    exclusions: list[SalaryExclusion] = []

    for posting in sorted(
        postings,
        key=lambda item: item.posting_id,
    ):
        if not has_salary(posting):
            missing_count += 1

        elif posting.salary_is_predicted is True:
            predicted_count += 1

        elif posting.salary_is_predicted is False:
            disclosed_ids.append(posting.posting_id)

        else:
            unknown_provenance_count += 1

        result = normalize_salary(posting)

        if result.salary is not None:
            candidates.append(result.salary)

        else:
            if result.exclusion_reason is None:
                raise RuntimeError("Salary exclusion reason missing.")

            exclusions.append(
                SalaryExclusion(
                    posting_id=posting.posting_id,
                    reason=result.exclusion_reason,
                )
            )

    selected_currency = select_currency(
        candidates=candidates,
        requested_currency=requested_currency,
        preferred_currency=preferred_currency,
    )

    normalized_salaries = []

    for candidate in candidates:
        if candidate.currency != selected_currency:
            exclusions.append(
                SalaryExclusion(
                    posting_id=candidate.posting_id,
                    reason="currency_mismatch",
                )
            )

        else:
            normalized_salaries.append(candidate)

    distribution = calculate_distribution(
        salaries=normalized_salaries,
        cohort=cohort,
        total_postings=total,
    )

    disclosed_count = len(disclosed_ids)

    usable_count = len(normalized_salaries)

    limitations = [
        "Only provider-marked non-predicted salaries are treated as disclosed.",
        "Provider salary provenance is not "
        "independently verified against employer "
        "advertisements.",
        "Adzuna salary periods and currencies may "
        "have been inferred during normalization.",
        "No currency conversion was performed.",
        "Salary values are not adjusted for tax, benefits, bonuses or equity.",
    ]

    if total == 0:
        limitations.append("No confirmed postings were available.")

    if predicted_count:
        limitations.append(
            f"{predicted_count} predicted salaries "
            "were excluded from compensation statistics."
        )

    if unknown_provenance_count:
        limitations.append(
            f"{unknown_provenance_count} salaries have unknown provenance."
        )

    if usable_count == 0:
        limitations.append(
            "No usable disclosed salaries; no compensation benchmark was calculated."
        )

    elif usable_count < 5:
        limitations.append(
            "Very small compensation sample; "
            "do not interpret the distribution as "
            "a reliable market-wide benchmark."
        )

    single_bound_count = sum(salary.single_bound for salary in normalized_salaries)

    if single_bound_count:
        limitations.append(
            f"{single_bound_count} salaries use "
            "a single disclosed bound as a point estimate."
        )

    annualized_count = sum(
        salary.original_period != "annual" for salary in normalized_salaries
    )

    if annualized_count:
        limitations.append(
            f"{annualized_count} salaries required period annualization."
        )

    exclusion_counts = Counter(item.reason for item in exclusions)

    if exclusion_counts["currency_mismatch"]:
        limitations.append(
            f"{exclusion_counts['currency_mismatch']} "
            "otherwise usable salaries were excluded "
            "because of currency mismatch."
        )

    if (
        total
        and percentage(
            disclosed_count,
            total,
        )
        < 30
    ):
        limitations.append(
            "Salary disclosure is below 30%; selection bias may be substantial."
        )

    return CompensationAnalytics(
        cohort=cohort,
        total_postings=total,
        postings_with_salary=total - missing_count,
        disclosed_salary_count=disclosed_count,
        predicted_salary_count=predicted_count,
        unknown_provenance_count=(unknown_provenance_count),
        missing_salary_count=missing_count,
        disclosure_rate=percentage(
            disclosed_count,
            total,
        ),
        usable_salary_count=usable_count,
        usable_salary_rate=percentage(
            usable_count,
            total,
        ),
        requested_currency=normalize_currency(requested_currency),
        selected_currency=selected_currency,
        distribution=distribution,
        normalized_salaries=normalized_salaries,
        exclusions=exclusions,
        disclosure_evidence=build_evidence(
            metric_id=(f"{cohort}.compensation.disclosure"),
            cohort=cohort,
            supporting_ids=disclosed_ids,
            denominator=total,
            methodology=(
                "Postings containing salary data "
                "explicitly marked non-predicted "
                "by the provider, divided by all "
                "confirmed cohort postings."
            ),
        ),
        limitations=limitations,
    )
