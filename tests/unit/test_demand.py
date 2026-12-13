from datetime import timedelta

import pytest

from talent_scout.analytics.demand import (
    analyze_demand,
    normalize_employer,
)


def test_empty_demand(
    analytics_reference_time,
):
    result = analyze_demand(
        [],
        "exact_match",
        analytics_reference_time,
    )

    assert result.posting_count == 0

    assert result.unique_employers == 0

    assert result.recency.median_age_days is None

    assert result.top_employers == []


def test_employer_case_normalization(
    make_analytics_posting,
    analytics_reference_time,
):
    postings = [
        make_analytics_posting(
            "1",
            company="Oracle",
        ),
        make_analytics_posting(
            "2",
            company="ORACLE",
        ),
        make_analytics_posting(
            "3",
            company=" oracle ",
        ),
    ]

    result = analyze_demand(
        postings,
        "exact_match",
        analytics_reference_time,
    )

    assert result.unique_employers == 1

    assert result.top_employers[0].count == 3

    assert result.largest_employer_share == 100.0


@pytest.mark.parametrize(
    "company",
    [
        None,
        "",
        "Unknown",
        "Confidential",
        "Undisclosed",
    ],
)
def test_unknown_employer(company):
    assert normalize_employer(company) is None


def test_unknown_employer_in_denominator(
    make_analytics_posting,
    analytics_reference_time,
):
    postings = [
        make_analytics_posting(
            "1",
            company="Oracle",
        ),
        make_analytics_posting(
            "2",
            company=None,
        ),
    ]

    result = analyze_demand(
        postings,
        "exact_match",
        analytics_reference_time,
    )

    assert result.postings_with_unknown_employer == 1

    assert result.top_employers[0].percentage == 50.0


def test_recency_boundaries(
    make_analytics_posting,
    analytics_reference_time,
):
    ages = [
        0,
        6,
        7,
        13,
        14,
        29,
        30,
        59,
        60,
    ]

    postings = [
        make_analytics_posting(
            str(index),
            created_at=(analytics_reference_time - timedelta(days=age)),
        )
        for index, age in enumerate(ages)
    ]

    result = analyze_demand(
        postings,
        "exact_match",
        analytics_reference_time,
    )

    assert result.recency.posted_last_7_days == 2

    assert result.recency.posted_last_30_days == 6

    assert [bucket.count for bucket in result.recency.buckets] == [2, 2, 2, 2, 1]


def test_missing_and_future_dates(
    make_analytics_posting,
    analytics_reference_time,
):
    postings = [
        make_analytics_posting(
            "1",
            created_at=None,
        ),
        make_analytics_posting(
            "2",
            created_at=(analytics_reference_time + timedelta(days=1)),
        ),
        make_analytics_posting(
            "3",
            created_at=(analytics_reference_time - timedelta(days=4)),
        ),
    ]

    result = analyze_demand(
        postings,
        "exact_match",
        analytics_reference_time,
    )

    assert result.recency.missing_dates == 1

    assert result.recency.future_dates == 1

    assert result.recency.known_dates == 1

    assert result.recency.median_age_days == 4.0


def test_title_frequency(
    make_analytics_posting,
    analytics_reference_time,
):
    postings = [
        make_analytics_posting(
            "1",
            title="Software Engineer",
        ),
        make_analytics_posting(
            "2",
            title="SOFTWARE ENGINEER",
        ),
        make_analytics_posting(
            "3",
            title="Software Developer",
        ),
    ]

    result = analyze_demand(
        postings,
        "exact_match",
        analytics_reference_time,
    )

    assert result.title_distribution[0].count == 2

    assert result.title_distribution[0].percentage == 66.67


def test_demand_evidence_ids(
    make_analytics_posting,
    analytics_reference_time,
):
    postings = [
        make_analytics_posting("1"),
        make_analytics_posting("2"),
    ]

    result = analyze_demand(
        postings,
        "exact_match",
        analytics_reference_time,
    )

    assert result.evidence.posting_ids == [
        "adzuna:us:1",
        "adzuna:us:2",
    ]


def test_large_demand_sample(
    make_analytics_posting,
    analytics_reference_time,
):
    postings = [make_analytics_posting(str(index)) for index in range(251)]

    result = analyze_demand(
        postings,
        "exact_match",
        analytics_reference_time,
    )

    assert result.posting_count == 251

    assert result.unique_employers == 1

    assert result.top_employers[0].count == 251
