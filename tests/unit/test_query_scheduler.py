from talent_scout.processing.query_scheduler import (
    build_query_candidates,
    executed_query_keys,
)
from talent_scout.schemas.search import SearchPlan


def make_plan():
    return SearchPlan(
        primary_title="Software Engineer",
        title_variants=[
            "Software Engineer",
            "Software Developer",
            "Software Development Engineer",
        ],
        location="Texas",
        country_code="us",
        lookback_days=30,
        target_postings=250,
        minimum_postings=50,
    )


def record(
    title="Software Engineer",
    page=1,
    days=30,
    received=50,
    new=40,
    status="success",
):
    return {
        "title": title,
        "page": page,
        "lookback_days": days,
        "received_count": received,
        "new_unique_count": new,
        "status": status,
    }


def test_initial_primary_title():
    candidates = build_query_candidates(
        make_plan(),
        [],
        30,
    )

    assert candidates[0].title == "Software Engineer"

    assert candidates[0].page == 1


def test_unused_variants_prioritized():
    candidates = build_query_candidates(
        make_plan(),
        [record()],
        30,
    )

    assert candidates[0].title == "Software Developer"


def test_productive_query_can_paginate():
    candidates = build_query_candidates(
        make_plan(),
        [record()],
        30,
    )

    assert any(
        candidate.title == "Software Engineer" and candidate.page == 2
        for candidate in candidates
    )


def test_short_page_not_paginated():
    candidates = build_query_candidates(
        make_plan(),
        [record(received=12)],
        30,
    )

    assert not any(candidate.title == "Software Engineer" for candidate in candidates)


def test_duplicate_only_page_not_paginated():
    candidates = build_query_candidates(
        make_plan(),
        [record(new=0)],
        30,
    )

    assert not any(candidate.title == "Software Engineer" for candidate in candidates)


def test_expanded_window_is_new_query():
    candidates = build_query_candidates(
        make_plan(),
        [record()],
        60,
    )

    assert any(
        candidate.title == "Software Engineer" and candidate.page == 1
        for candidate in candidates
    )


def test_case_insensitive_history():
    keys = executed_query_keys([record(title="SOFTWARE ENGINEER")])

    assert (
        "software engineer",
        1,
        30,
    ) in keys


def test_failed_query_not_repeated():
    candidates = build_query_candidates(
        make_plan(),
        [
            record(
                received=0,
                new=0,
                status="failed",
            )
        ],
        30,
    )

    assert not any(candidate.title == "Software Engineer" for candidate in candidates)
