from types import SimpleNamespace

from talent_scout.graph.nodes.coverage import (
    assess_coverage,
    broaden_search,
)
from talent_scout.graph.routing import after_coverage
from talent_scout.schemas.search import SearchPlan


def make_settings():
    return SimpleNamespace(
        search_max_retries=2,
        search_max_tool_calls=30,
        search_max_postings=400,
    )


def make_state(count=0):
    plan = SearchPlan(
        primary_title="Data Analyst",
        title_variants=["Data Analyst"],
        location="London",
        country_code="gb",
        lookback_days=30,
        target_postings=250,
        minimum_postings=50,
    )

    postings = [{"posting_id": str(index)} for index in range(count)]

    return {
        "search_plan": plan,
        "raw_postings": postings,
        "relevant_postings": postings,
        "relevance_decisions": [],
        "search_attempts": [],
        "search_retry_count": 0,
        "active_lookback_days": 30,
        "tool_calls_used": 0,
        "retrieval_warnings": [],
    }


def test_target_met():
    state = make_state(250)
    state.update(assess_coverage(state))

    assert state["retrieval_statistics"]["coverage"] == "target_met"

    assert (
        after_coverage(
            state,
            make_settings(),
        )
        == "finalize"
    )


def test_sufficient_coverage():
    state = make_state(60)
    state.update(assess_coverage(state))

    assert state["retrieval_statistics"]["coverage"] == "sufficient"


def test_insufficient_coverage_broadens():
    state = make_state(10)
    state.update(assess_coverage(state))

    assert (
        after_coverage(
            state,
            make_settings(),
        )
        == "broaden"
    )


def test_broadening_limit():
    state = make_state(10)
    state["search_retry_count"] = 2
    state.update(assess_coverage(state))

    assert (
        after_coverage(
            state,
            make_settings(),
        )
        == "finalize"
    )


def test_broadening_preserves_geography():
    state = make_state(10)

    update = broaden_search(
        state,
        make_settings(),
    )

    assert update["search_retry_count"] == 1
    assert update["active_lookback_days"] == 60
    assert "search_plan" not in update


def test_exhausted_tool_budget():
    state = make_state(10)
    state["tool_calls_used"] = 30
    state.update(assess_coverage(state))

    assert (
        after_coverage(
            state,
            make_settings(),
        )
        == "finalize"
    )


def test_fatal_provider_error_stops():
    state = make_state(0)
    state["retrieval_fatal_error"] = "Authentication failed"

    state.update(assess_coverage(state))

    assert (
        after_coverage(
            state,
            make_settings(),
        )
        == "finalize"
    )
