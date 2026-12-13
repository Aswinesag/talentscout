from __future__ import annotations

from datetime import UTC, datetime

from talent_scout.analytics.compensation import (
    analyze_compensation,
)
from talent_scout.analytics.demand import (
    analyze_demand,
    as_utc,
)
from talent_scout.analytics.evidence import (
    validate_unique_postings,
)
from talent_scout.processing.normalization import (
    COUNTRY_CURRENCIES,
)
from talent_scout.schemas.analytics import (
    AnalyticsContext,
    CohortAnalytics,
    MarketAnalytics,
)
from talent_scout.schemas.evidence import CohortName
from talent_scout.schemas.posting import JobPosting


def resolve_reference_time(
    postings: list[JobPosting],
) -> datetime:
    """
    Use the latest retrieval timestamp for reproducible
    historical analysis.
    """

    if not postings:
        return datetime.now(UTC)

    return max(as_utc(posting.retrieved_at) for posting in postings)


def analyze_cohort(
    postings: list[JobPosting],
    cohort: CohortName,
    context: AnalyticsContext,
) -> CohortAnalytics:
    """Analyze one isolated posting cohort."""

    postings = validate_unique_postings(postings)

    demand = analyze_demand(
        postings=postings,
        cohort=cohort,
        reference_time=context.reference_time,
    )

    compensation = analyze_compensation(
        postings=postings,
        cohort=cohort,
        requested_currency=(context.requested_currency),
        preferred_currency=COUNTRY_CURRENCIES.get(context.country_code),
    )

    return CohortAnalytics(
        cohort=cohort,
        demand=demand,
        compensation=compensation,
    )


def analyze_market(
    exact_postings: list[JobPosting],
    occupational_postings: list[JobPosting],
    context: AnalyticsContext,
) -> MarketAnalytics:
    """
    Build complete deterministic market analytics.

    Cohorts are never combined into a single denominator.
    """

    exact_postings = validate_unique_postings(exact_postings)

    occupational_postings = validate_unique_postings(occupational_postings)

    occupational_by_id = {
        posting.posting_id: posting for posting in occupational_postings
    }

    for posting in exact_postings:
        matching = occupational_by_id.get(posting.posting_id)

        if matching is None:
            raise ValueError("Exact-match posting is missing from occupational cohort.")

        if posting != matching:
            raise ValueError("Posting content differs between analytical cohorts.")

    exact_analytics = analyze_cohort(
        postings=exact_postings,
        cohort="exact_match",
        context=context,
    )

    occupational_analytics = analyze_cohort(
        postings=occupational_postings,
        cohort="occupational",
        context=context,
    )

    limitations = [
        "All metrics describe retrieved and confirmed postings, not the entire market.",
        "Exact-match analytics are authoritative "
        "for the specified hiring requirements.",
        "Occupational analytics provide separate broader role-market context.",
        "Job advertisements measure observed hiring demand, not candidate supply.",
    ]

    if context.coverage == "incomplete":
        limitations.append(
            "Retrieval or relevance processing "
            "was incomplete. Absence of confirmed "
            "evidence must not be interpreted "
            "as absence of market demand."
        )

    elif context.coverage == "limited":
        limitations.append(
            "The retrieval sample did not meet the configured minimum coverage."
        )

    elif context.coverage == "empty":
        limitations.append(
            "No confirmed exact-match postings were found in the executed searches."
        )

    if len(exact_postings) < 10:
        limitations.append("Exact-match sample contains fewer than ten postings.")

    limitations.extend(context.retrieval_warnings)

    return MarketAnalytics(
        context=context,
        exact_match=exact_analytics,
        occupational=occupational_analytics,
        limitations=list(dict.fromkeys(limitations)),
    )
