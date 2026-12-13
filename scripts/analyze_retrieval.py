from __future__ import annotations

import argparse
import json
from pathlib import Path
from uuid import UUID

from talent_scout.analytics.aggregation import (
    analyze_market,
    resolve_reference_time,
)
from talent_scout.processing.persistence import (
    atomic_write_json,
)
from talent_scout.schemas.analytics import (
    AnalyticsContext,
    CohortAnalytics,
)
from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.retrieval import (
    RetrievalStatistics,
)
from talent_scout.schemas.search import SearchPlan


def read_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Required retrieval artifact missing: {path}")

    return json.loads(path.read_text(encoding="utf-8"))


def load_postings(
    path: Path,
) -> list[JobPosting]:
    records = read_json(path)

    if not isinstance(records, list):
        raise ValueError(f"Expected posting array: {path}")

    return [JobPosting.model_validate(record) for record in records]


def print_cohort(
    analytics: CohortAnalytics,
) -> None:
    demand = analytics.demand

    compensation = analytics.compensation

    print("\n" + "=" * 70)

    print(f"COHORT: {analytics.cohort.upper()}")

    print("=" * 70)

    print(f"Confirmed postings: {demand.posting_count}")

    print(f"Unique employers: {demand.unique_employers}")

    print(f"Posted in last 7 days: {demand.recency.posted_last_7_days}")

    print(f"Posted in last 30 days: {demand.recency.posted_last_30_days}")

    print(f"Median posting age: {demand.recency.median_age_days}")

    print("\nTop employers:")

    for employer in demand.top_employers:
        print(f"  {employer.label}: {employer.count} ({employer.percentage:.2f}%)")

    print("\nTitle distribution:")

    for title in demand.title_distribution:
        print(f"  {title.label}: {title.count} ({title.percentage:.2f}%)")

    print("\nCompensation:")

    print(f"Disclosed salaries: {compensation.disclosed_salary_count}")

    print(f"Predicted salaries: {compensation.predicted_salary_count}")

    print(f"Unknown salary provenance: {compensation.unknown_provenance_count}")

    print(f"Salary disclosure rate: {compensation.disclosure_rate:.2f}%")

    print(f"Usable salary count: {compensation.usable_salary_count}")

    print(f"Usable salary rate: {compensation.usable_salary_rate:.2f}%")

    distribution = compensation.distribution

    if distribution is None:
        print("Salary benchmark: unavailable")

    else:
        currency = distribution.currency

        print(f"Median annual salary: {currency} {distribution.median:,.2f}")

        print(
            "Middle 50% range: "
            f"{currency} "
            f"{distribution.first_quartile:,.2f}"
            " - "
            f"{distribution.third_quartile:,.2f}"
        )

        print(f"Salary sample size: {distribution.sample_size}")

    print("\nLimitations:")

    for limitation in dict.fromkeys(demand.limitations + compensation.limitations):
        print(f"  - {limitation}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze stored TalentScout retrieval artifacts without external API calls."
        )
    )

    parser.add_argument(
        "thread_id",
        type=UUID,
    )

    args = parser.parse_args()

    thread_id = str(args.thread_id)

    root = Path(__file__).resolve().parents[1]

    source = root / "artifacts" / "retrieval" / thread_id

    if not source.is_dir():
        parser.error(f"Retrieval artifact directory missing: {source}")

    plan = SearchPlan.model_validate(read_json(source / "search_plan.json"))

    raw_postings = load_postings(source / "raw_postings.json")

    exact_postings = load_postings(source / "relevant_postings.json")

    occupational_postings = load_postings(source / "occupational_postings.json")

    statistics = RetrievalStatistics.model_validate(
        read_json(source / "retrieval_statistics.json")
    )

    run_notes_path = source / "run_notes.json"

    run_notes = read_json(run_notes_path) if run_notes_path.is_file() else {}

    if statistics.unique_postings != len(raw_postings):
        raise ValueError(
            "Stored raw posting count does not match retrieval statistics."
        )

    if statistics.relevant_postings != len(exact_postings):
        raise ValueError(
            "Stored exact-match count does not match retrieval statistics."
        )

    raw_ids = {posting.posting_id for posting in raw_postings}

    if len(raw_ids) != len(raw_postings):
        raise ValueError("Duplicate raw posting IDs.")

    if not all(posting.posting_id in raw_ids for posting in occupational_postings):
        raise ValueError(
            "Occupational cohort contains postings outside the retrieved dataset."
        )

    context = AnalyticsContext(
        role=plan.primary_title,
        location=plan.location,
        country_code=plan.country_code,
        requested_currency=plan.currency,
        lookback_days=plan.lookback_days,
        reference_time=resolve_reference_time(raw_postings),
        coverage=statistics.coverage,
        retained_postings=len(raw_postings),
        completed_assessments=(statistics.completed_assessments),
        failed_assessments=(statistics.failed_assessments),
        pending_assessments=(statistics.pending_assessments),
        retrieval_warnings=run_notes.get(
            "retrieval_warnings",
            [],
        ),
    )

    analytics = analyze_market(
        exact_postings=exact_postings,
        occupational_postings=(occupational_postings),
        context=context,
    )

    output = root / "artifacts" / "analytics" / thread_id

    atomic_write_json(
        output / "market_analytics.json",
        analytics.model_dump(mode="json"),
    )

    atomic_write_json(
        output / "demand_analytics.json",
        {
            "exact_match": (analytics.exact_match.demand.model_dump(mode="json")),
            "occupational": (analytics.occupational.demand.model_dump(mode="json")),
        },
    )

    atomic_write_json(
        output / "compensation_analytics.json",
        {
            "exact_match": (analytics.exact_match.compensation.model_dump(mode="json")),
            "occupational": (
                analytics.occupational.compensation.model_dump(mode="json")
            ),
        },
    )

    print("=" * 70)

    print("TALENTSCOUT | MARKET ANALYTICS ENGINE")

    print("=" * 70)

    print(f"Thread ID: {thread_id}")

    print(f"Role: {context.role}")

    print(f"Location: {context.location}")

    print(f"Coverage: {context.coverage}")

    print(f"Reference time: {context.reference_time.isoformat()}")

    print_cohort(analytics.exact_match)

    print_cohort(analytics.occupational)

    print("\n" + "=" * 70)

    print("ANALYTICS EXECUTION COMPLETE")

    print("=" * 70)

    print("New Adzuna calls: 0")

    print("New LLM calls: 0")

    print(f"Analytics artifacts: {output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
