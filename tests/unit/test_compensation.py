import pytest

from talent_scout.analytics.compensation import (
    analyze_compensation,
    calculate_quantile,
)


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0, 10),
        (0.25, 17.5),
        (0.5, 25),
        (0.75, 32.5),
        (1, 40),
    ],
)
def test_quantile(
    probability,
    expected,
):
    assert (
        calculate_quantile(
            [10, 20, 30, 40],
            probability,
        )
        == expected
    )


def test_single_value_quantile():
    assert (
        calculate_quantile(
            [70000],
            0.25,
        )
        == 70000
    )


def test_empty_quantile():
    with pytest.raises(ValueError):
        calculate_quantile([], 0.5)


def test_empty_compensation():
    result = analyze_compensation(
        [],
        "exact_match",
    )

    assert result.total_postings == 0

    assert result.disclosure_rate == 0.0

    assert result.distribution is None


def test_salary_distribution(
    make_analytics_posting,
):
    amounts = [
        40000,
        50000,
        60000,
        70000,
        80000,
    ]

    postings = [
        make_analytics_posting(
            str(index),
            salary_min=amount,
            salary_max=amount,
        )
        for index, amount in enumerate(amounts)
    ]

    result = analyze_compensation(
        postings,
        "exact_match",
    )

    distribution = result.distribution

    assert distribution is not None

    assert distribution.median == 60000

    assert distribution.first_quartile == 50000

    assert distribution.third_quartile == 70000


def test_salary_provenance_accounting(
    make_analytics_posting,
):
    postings = [
        make_analytics_posting("1"),
        make_analytics_posting(
            "2",
            salary_is_predicted=True,
        ),
        make_analytics_posting(
            "3",
            salary_is_predicted=None,
        ),
        make_analytics_posting(
            "4",
            salary_min=None,
            salary_max=None,
        ),
    ]

    result = analyze_compensation(
        postings,
        "exact_match",
    )

    assert result.disclosed_salary_count == 1

    assert result.predicted_salary_count == 1

    assert result.unknown_provenance_count == 1

    assert result.missing_salary_count == 1

    assert result.disclosure_rate == 25.0

    assert result.usable_salary_count == 1


def test_requested_currency_respected(
    make_analytics_posting,
):
    postings = [
        make_analytics_posting(
            "1",
            salary_currency="USD",
        ),
        make_analytics_posting(
            "2",
            salary_currency="GBP",
        ),
    ]

    result = analyze_compensation(
        postings,
        "exact_match",
        requested_currency="GBP",
    )

    assert result.selected_currency == "GBP"

    assert result.usable_salary_count == 1

    assert result.disclosure_rate == 100.0

    assert result.usable_salary_rate == 50.0


def test_unavailable_requested_currency(
    make_analytics_posting,
):
    result = analyze_compensation(
        [make_analytics_posting()],
        "exact_match",
        requested_currency="EUR",
    )

    assert result.selected_currency == "EUR"

    assert result.distribution is None

    assert result.usable_salary_count == 0


def test_preferred_country_currency(
    make_analytics_posting,
):
    postings = [
        make_analytics_posting(
            "1",
            salary_currency="USD",
        ),
        make_analytics_posting(
            "2",
            salary_currency="GBP",
        ),
        make_analytics_posting(
            "3",
            salary_currency="GBP",
        ),
    ]

    result = analyze_compensation(
        postings,
        "exact_match",
        preferred_currency="USD",
    )

    assert result.selected_currency == "USD"

    assert result.usable_salary_count == 1


def test_disclosed_but_unusable_salary(
    make_analytics_posting,
):
    result = analyze_compensation(
        [
            make_analytics_posting(
                salary_period="unknown",
            )
        ],
        "exact_match",
    )

    assert result.disclosure_rate == 100.0

    assert result.usable_salary_rate == 0.0

    assert result.distribution is None


def test_global_large_sample_median(
    make_analytics_posting,
):
    postings = [
        make_analytics_posting(
            str(index),
            salary_min=40000 + index * 100,
            salary_max=40000 + index * 100,
        )
        for index in range(251)
    ]

    result = analyze_compensation(
        postings,
        "exact_match",
    )

    assert result.distribution is not None

    assert result.distribution.sample_size == 251

    assert result.distribution.median == 52500

    assert result.usable_salary_count == 251
