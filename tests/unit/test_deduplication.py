from datetime import UTC, datetime

from talent_scout.processing.deduplication import (
    canonical_url,
    deduplicate_postings,
)
from talent_scout.schemas.posting import JobPosting


def make_posting(
    posting_id: str,
    url: str | None = None,
    description: str = "Short description.",
):
    return JobPosting(
        posting_id=posting_id,
        source_id=posting_id,
        title="Data Analyst",
        company="Example Test Employer",
        location="London",
        country_code="gb",
        description=description,
        source_url=url,
        created_at=datetime(2026, 12, 1, tzinfo=UTC),
        retrieved_at=datetime.now(UTC),
        search_title="Data Analyst",
        search_attempt=0,
    )


def test_duplicate_source_id():
    posting = make_posting("one")

    result, duplicates = deduplicate_postings([posting, posting])

    assert len(result) == 1
    assert duplicates == 1


def test_tracking_parameters_removed():
    result = canonical_url("https://example.com/job/1?utm_source=test&job_id=1")

    assert result == ("https://example.com/job/1?job_id=1")


def test_duplicate_url():
    first = make_posting(
        "one",
        "https://example.com/job/1",
    )

    second = make_posting(
        "two",
        "https://example.com/job/1?utm_source=test",
    )

    result, duplicates = deduplicate_postings([first, second])

    assert len(result) == 1
    assert duplicates == 1


def test_distinct_vacancies_preserved():
    first = make_posting("one")
    second = make_posting("two")

    result, duplicates = deduplicate_postings([first, second])

    assert len(result) == 2
    assert duplicates == 0


def test_exact_description_fingerprint():
    description = (
        "The successful candidate will analyze "
        "business datasets, prepare reporting "
        "dashboards and collaborate with internal "
        "engineering and product teams."
    )

    first = make_posting(
        "one",
        description=description,
    )

    second = make_posting(
        "two",
        description=description,
    )

    result, duplicates = deduplicate_postings([first, second])

    assert len(result) == 1
    assert duplicates == 1
