from datetime import UTC, datetime, timedelta

import pytest

from talent_scout.schemas.posting import JobPosting


@pytest.fixture
def analytics_reference_time():
    return datetime(
        2026,
        12,
        13,
        12,
        0,
        tzinfo=UTC,
    )


@pytest.fixture
def make_analytics_posting(
    analytics_reference_time,
):
    def factory(
        identifier="1",
        **overrides,
    ):
        values = {
            "posting_id": (f"adzuna:us:{identifier}"),
            "source_id": str(identifier),
            "title": "Software Engineer",
            "company": "Example Employer",
            "location": "Texas",
            "country_code": "us",
            "description": ("Software development using Python and SQL."),
            "contract_time": "full_time",
            "salary_min": 60000.0,
            "salary_max": 80000.0,
            "salary_currency": "USD",
            "salary_period": "annual",
            "salary_is_predicted": False,
            "created_at": (analytics_reference_time - timedelta(days=2)),
            "retrieved_at": (analytics_reference_time),
            "search_title": "Software Engineer",
            "search_attempt": 0,
        }

        values.update(overrides)

        return JobPosting.model_validate(values)

    return factory
