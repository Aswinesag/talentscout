from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from datetime import UTC, datetime
from statistics import median

from talent_scout.analytics.evidence import (
    build_evidence,
    percentage,
    validate_unique_postings,
)
from talent_scout.schemas.demand import (
    DemandAnalytics,
    RecencyBucket,
    RecencyStatistics,
)
from talent_scout.schemas.evidence import (
    CohortName,
    FrequencyMetric,
)
from talent_scout.schemas.posting import JobPosting

UNKNOWN_EMPLOYERS = frozenset(
    {
        "",
        "unknown",
        "confidential",
        "undisclosed",
        "not disclosed",
        "not specified",
        "n/a",
        "none",
        "anonymous",
    }
)


RECENCY_INTERVALS = (
    ("0-6 days", 0, 6),
    ("7-13 days", 7, 13),
    ("14-29 days", 14, 29),
    ("30-59 days", 30, 59),
    ("60+ days", 60, None),
)


def normalize_label(value: str) -> str:
    """Normalize case, Unicode and whitespace."""

    value = unicodedata.normalize(
        "NFKC",
        value,
    )

    value = re.sub(
        r"\s+",
        " ",
        value,
    )

    return value.strip().casefold()


def normalize_employer(
    value: str | None,
) -> str | None:
    """
    Conservative employer normalization.

    Legal suffixes are intentionally preserved to avoid
    merging unrelated legal entities.
    """

    if value is None:
        return None

    normalized = normalize_label(value)

    if normalized in UNKNOWN_EMPLOYERS:
        return None

    return normalized


def as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)

    return value.astimezone(UTC)


def posting_age_days(
    created_at: datetime,
    reference_time: datetime,
) -> int:
    delta = as_utc(reference_time) - as_utc(created_at)

    return delta.days


def calculate_recency(
    postings: list[JobPosting],
    cohort: CohortName,
    reference_time: datetime,
) -> RecencyStatistics:
    """Calculate publication-date statistics."""

    postings = validate_unique_postings(postings)

    reference_time = as_utc(reference_time)

    total = len(postings)

    known_ages: dict[str, int] = {}

    missing_dates = 0

    future_dates = 0

    for posting in postings:
        if posting.created_at is None:
            missing_dates += 1
            continue

        age = posting_age_days(
            posting.created_at,
            reference_time,
        )

        if age < 0:
            future_dates += 1
            continue

        known_ages[posting.posting_id] = age

    buckets = []

    for index, (
        label,
        lower,
        upper,
    ) in enumerate(RECENCY_INTERVALS):
        matching_ids = [
            posting_id
            for posting_id, age in known_ages.items()
            if age >= lower and (upper is None or age <= upper)
        ]

        buckets.append(
            RecencyBucket(
                label=label,
                minimum_age_days=lower,
                maximum_age_days=upper,
                count=len(matching_ids),
                percentage=percentage(
                    len(matching_ids),
                    total,
                ),
                evidence=build_evidence(
                    metric_id=(f"{cohort}.recency.bucket.{index}"),
                    cohort=cohort,
                    supporting_ids=matching_ids,
                    denominator=total,
                    methodology=(
                        "Elapsed UTC publication age within the specified interval."
                    ),
                ),
            )
        )

    limitations = []

    if missing_dates:
        limitations.append(f"{missing_dates} postings have no publication date.")

    if future_dates:
        limitations.append(
            f"{future_dates} postings have future publication dates and were excluded."
        )

    return RecencyStatistics(
        reference_time=reference_time,
        known_dates=len(known_ages),
        missing_dates=missing_dates,
        future_dates=future_dates,
        median_age_days=(float(median(known_ages.values())) if known_ages else None),
        posted_last_7_days=sum(age < 7 for age in known_ages.values()),
        posted_last_30_days=sum(age < 30 for age in known_ages.values()),
        buckets=buckets,
        evidence=build_evidence(
            metric_id=f"{cohort}.recency",
            cohort=cohort,
            supporting_ids=known_ages.keys(),
            denominator=total,
            methodology=("Publication ages computed using elapsed UTC days."),
            limitations=limitations,
        ),
    )


def build_frequency_metrics(
    groups: dict[str, list[str]],
    display_labels: dict[str, str],
    total: int,
    cohort: CohortName,
    metric_prefix: str,
    limit: int | None = None,
) -> list[FrequencyMetric]:
    """Rank frequencies deterministically."""

    if limit is not None and limit < 1:
        raise ValueError("Frequency limit must be positive.")

    ranked = sorted(
        groups.items(),
        key=lambda item: (
            -len(item[1]),
            item[0],
        ),
    )

    if limit is not None:
        ranked = ranked[:limit]

    metrics = []

    for rank, (
        normalized_label,
        posting_ids,
    ) in enumerate(ranked, start=1):
        count = len(posting_ids)

        metrics.append(
            FrequencyMetric(
                label=display_labels[normalized_label],
                count=count,
                percentage=percentage(
                    count,
                    total,
                ),
                evidence=build_evidence(
                    metric_id=(f"{cohort}.{metric_prefix}.{rank}"),
                    cohort=cohort,
                    supporting_ids=posting_ids,
                    denominator=total,
                    methodology=("Unique posting frequency within the entire cohort."),
                ),
            )
        )

    return metrics


def analyze_demand(
    postings: list[JobPosting],
    cohort: CohortName,
    reference_time: datetime,
    top_employer_limit: int = 10,
    top_title_limit: int = 15,
) -> DemandAnalytics:
    """Compute observed demand without model inference."""

    postings = validate_unique_postings(postings)

    total = len(postings)

    employer_groups: dict[str, list[str]] = defaultdict(list)

    title_groups: dict[str, list[str]] = defaultdict(list)

    employer_labels: dict[str, str] = {}

    title_labels: dict[str, str] = {}

    unknown_employer_count = 0

    for posting in sorted(
        postings,
        key=lambda item: item.posting_id,
    ):
        employer_key = normalize_employer(posting.company)

        if employer_key is None:
            unknown_employer_count += 1

        else:
            employer_groups[employer_key].append(posting.posting_id)

            employer_labels.setdefault(
                employer_key,
                posting.company or employer_key,
            )

        title_key = normalize_label(posting.title)

        title_groups[title_key].append(posting.posting_id)

        title_labels.setdefault(
            title_key,
            posting.title,
        )

    top_employers = build_frequency_metrics(
        groups=employer_groups,
        display_labels=employer_labels,
        total=total,
        cohort=cohort,
        metric_prefix="employer",
        limit=top_employer_limit,
    )

    title_distribution = build_frequency_metrics(
        groups=title_groups,
        display_labels=title_labels,
        total=total,
        cohort=cohort,
        metric_prefix="title",
        limit=top_title_limit,
    )

    recency = calculate_recency(
        postings=postings,
        cohort=cohort,
        reference_time=reference_time,
    )

    limitations = [
        "Observed postings represent the retrieved sample, not total market vacancies.",
        "Employer frequency does not measure market-wide employer share.",
        "Publication dates do not establish whether a vacancy has since been filled.",
    ]

    if total == 0:
        limitations.append("No confirmed postings were available for demand analysis.")

    elif total < 10:
        limitations.append(
            "Very small sample; demand patterns may not be representative."
        )

    if unknown_employer_count:
        limitations.append(
            f"{unknown_employer_count} postings have unknown employer identities."
        )

    if len(employer_groups) > top_employer_limit:
        limitations.append(
            f"Employer ranking is truncated to the top {top_employer_limit} employers."
        )

    if len(title_groups) > top_title_limit:
        limitations.append(
            f"Title ranking is truncated to the top {top_title_limit} titles."
        )

    largest_employer_share = top_employers[0].percentage if top_employers else None

    if largest_employer_share is not None and largest_employer_share >= 50:
        limitations.append(
            "At least half of the observed cohort comes from one employer."
        )

    return DemandAnalytics(
        cohort=cohort,
        posting_count=total,
        unique_employers=len(employer_groups),
        postings_with_known_employer=(total - unknown_employer_count),
        postings_with_unknown_employer=(unknown_employer_count),
        top_employers=top_employers,
        title_distribution=title_distribution,
        largest_employer_share=(largest_employer_share),
        recency=recency,
        evidence=build_evidence(
            metric_id=f"{cohort}.demand.volume",
            cohort=cohort,
            supporting_ids=[posting.posting_id for posting in postings],
            denominator=total,
            methodology=(
                "Count of unique confirmed postings in the analytical cohort."
            ),
            limitations=limitations,
        ),
        limitations=limitations,
    )
