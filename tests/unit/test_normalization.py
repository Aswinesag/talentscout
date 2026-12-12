from talent_scout.processing.normalization import (
    normalize_posting,
    parse_salary,
)
from talent_scout.schemas.retrieval import SearchQuery


def make_query():
    return SearchQuery(
        title="Data Analyst",
        location="London",
        country_code="gb",
        lookback_days=30,
    )


def make_raw():
    return {
        "id": "12345",
        "title": "Data Analyst",
        "company": {"display_name": "Example Test Employer"},
        "location": {"display_name": "London, UK"},
        "description": ("Analyze data using SQL and Python."),
        "salary_min": 40000,
        "salary_max": 50000,
        "salary_is_predicted": "0",
        "created": "2026-12-01T10:00:00Z",
        "redirect_url": ("https://example.com/jobs/12345"),
    }


def test_normalize_valid_posting():
    posting = normalize_posting(
        make_raw(),
        make_query(),
        0,
    )

    assert posting is not None
    assert posting.posting_id == "adzuna:gb:12345"
    assert posting.salary_currency == "GBP"
    assert posting.salary_min == 40000
    assert posting.salary_is_predicted is False


def test_missing_id_rejected():
    raw = make_raw()
    raw.pop("id")

    assert (
        normalize_posting(
            raw,
            make_query(),
            0,
        )
        is None
    )


def test_missing_salary_preserved():
    raw = make_raw()
    raw.pop("salary_min")
    raw.pop("salary_max")

    posting = normalize_posting(
        raw,
        make_query(),
        0,
    )

    assert posting is not None
    assert posting.salary_min is None
    assert posting.salary_max is None


def test_invalid_salary_range_removed():
    raw = make_raw()
    raw["salary_min"] = 90000
    raw["salary_max"] = 40000

    posting = normalize_posting(
        raw,
        make_query(),
        0,
    )

    assert posting is not None
    assert posting.salary_min is None
    assert posting.salary_max is None


def test_invalid_salary_values():
    for value in (
        -1,
        0,
        "invalid",
        float("nan"),
        float("inf"),
        True,
    ):
        assert parse_salary(value) is None


def test_predicted_salary_preserved():
    raw = make_raw()
    raw["salary_is_predicted"] = "1"

    posting = normalize_posting(
        raw,
        make_query(),
        0,
    )

    assert posting is not None
    assert posting.salary_is_predicted is True


def test_html_removed():
    raw = make_raw()
    raw["title"] = "<b>Data Analyst</b>"

    posting = normalize_posting(
        raw,
        make_query(),
        0,
    )

    assert posting is not None
    assert posting.title == "Data Analyst"
