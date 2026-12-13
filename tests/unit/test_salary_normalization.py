import pytest

from talent_scout.analytics.salary_normalization import (
    normalize_salary,
)


def test_annual_salary(
    make_analytics_posting,
):
    result = normalize_salary(make_analytics_posting())

    assert result.salary is not None

    assert result.salary.annual_midpoint == 70000


@pytest.mark.parametrize(
    ("period", "amount", "expected"),
    [
        ("monthly", 5000, 60000),
        ("weekly", 1000, 52000),
        ("daily", 200, 52000),
        ("hourly", 50, 104000),
    ],
)
def test_annualization(
    make_analytics_posting,
    period,
    amount,
    expected,
):
    posting = make_analytics_posting(
        salary_min=amount,
        salary_max=amount,
        salary_period=period,
        contract_time="full_time",
    )

    result = normalize_salary(posting)

    assert result.salary is not None

    assert result.salary.annual_midpoint == expected


def test_predicted_salary_excluded(
    make_analytics_posting,
):
    posting = make_analytics_posting(
        salary_is_predicted=True,
    )

    result = normalize_salary(posting)

    assert result.salary is None

    assert result.exclusion_reason == "predicted_salary"


def test_unknown_provenance_excluded(
    make_analytics_posting,
):
    posting = make_analytics_posting(
        salary_is_predicted=None,
    )

    result = normalize_salary(posting)

    assert result.exclusion_reason == "unknown_salary_provenance"


def test_missing_salary(
    make_analytics_posting,
):
    posting = make_analytics_posting(
        salary_min=None,
        salary_max=None,
    )

    result = normalize_salary(posting)

    assert result.exclusion_reason == "missing_salary"


def test_single_salary_bound(
    make_analytics_posting,
):
    posting = make_analytics_posting(
        salary_min=70000,
        salary_max=None,
    )

    result = normalize_salary(posting)

    assert result.salary is not None

    assert result.salary.single_bound is True

    assert result.salary.annual_midpoint == 70000


def test_inverted_salary_range(
    make_analytics_posting,
):
    posting = make_analytics_posting(
        salary_min=90000,
        salary_max=50000,
    )

    result = normalize_salary(posting)

    assert result.exclusion_reason == "invalid_salary"


def test_zero_salary(
    make_analytics_posting,
):
    posting = make_analytics_posting(
        salary_min=0,
        salary_max=0,
    )

    result = normalize_salary(posting)

    assert result.exclusion_reason == "invalid_salary"


def test_currency_mismatch(
    make_analytics_posting,
):
    result = normalize_salary(
        make_analytics_posting(),
        target_currency="GBP",
    )

    assert result.exclusion_reason == "currency_mismatch"


def test_missing_currency(
    make_analytics_posting,
):
    result = normalize_salary(
        make_analytics_posting(
            salary_currency=None,
        )
    )

    assert result.exclusion_reason == "unknown_currency"


def test_unknown_period(
    make_analytics_posting,
):
    result = normalize_salary(
        make_analytics_posting(
            salary_period="unknown",
        )
    )

    assert result.exclusion_reason == "unknown_period"


@pytest.mark.parametrize(
    "contract_time",
    [
        None,
        "part_time",
    ],
)
def test_unsupported_annualization(
    make_analytics_posting,
    contract_time,
):
    result = normalize_salary(
        make_analytics_posting(
            salary_period="hourly",
            contract_time=contract_time,
        )
    )

    assert result.exclusion_reason == "unsupported_annualization"
