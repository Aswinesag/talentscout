"""Integration regressions for the Phase 6.2 correction.

Locks in the two live findings: retrieval legitimately finalizing
at the configured retention cap (with the stopping reason exposed),
and a reporting failure that must preserve partial research state
instead of discarding it.
"""

from types import SimpleNamespace

from talent_scout.evidence.verification import EvidenceVerificationError
from talent_scout.graph.builder import guarded_execution
from talent_scout.graph.nodes.coverage import (
    assess_coverage,
    broaden_search,
    finalize_retrieval,
)
from talent_scout.graph.routing import after_coverage
from talent_scout.schemas.search import SearchPlan


def make_settings(
    *,
    max_postings=400,
    max_retries=2,
    max_tool_calls=30,
):
    return SimpleNamespace(
        search_max_postings=max_postings,
        search_max_retries=max_retries,
        search_max_tool_calls=max_tool_calls,
    )


def make_plan():
    return SearchPlan(
        primary_title="Data Analyst",
        title_variants=["Data Analyst"],
        location="Bangalore",
        country_code="in",
        lookback_days=30,
        target_postings=250,
        minimum_postings=50,
    )


def make_state(
    *,
    raw_count=20,
    relevant_count=0,
    tool_calls=0,
    retries=0,
    lookback=30,
    attempts=None,
):
    postings = [{"posting_id": str(index)} for index in range(raw_count)]

    relevant = postings[:relevant_count]

    return {
        "search_plan": make_plan(),
        "raw_postings": postings,
        "relevant_postings": relevant,
        "relevance_decisions": [],
        "search_attempts": attempts or [],
        "search_retry_count": retries,
        "active_lookback_days": lookback,
        "tool_calls_used": tool_calls,
        "retrieval_warnings": [],
    }


def successful_attempt():
    return {
        "attempt": 0,
        "status": "success",
        "received_count": 50,
        "normalized_count": 50,
    }


# ----------------------------------------------------------------------
# Task C: bounded search broadening
# ----------------------------------------------------------------------


def test_zero_relevant_with_available_budget_broadens():
    state = make_state(raw_count=20, relevant_count=0)
    state.update(assess_coverage(state))

    assert state["retrieval_statistics"]["coverage"] == "empty"

    assert after_coverage(state, make_settings()) == "broaden"


def test_retention_cap_finalizes_retrieval_legitimately():
    # The live failure condition: 20 retained postings against a
    # configured cap of 20. Broadening cannot add unique
    # postings, so finalizing is correct — the reason must be
    # surfaced, not silently dropped.
    state = make_state(raw_count=20, relevant_count=0)
    state.update(assess_coverage(state))

    assert after_coverage(state, make_settings(max_postings=20)) == "finalize"


def test_broaden_search_is_bounded_at_two_attempts():
    state = make_state()
    state["search_retry_count"] = 2

    try:
        broaden_search(state, make_settings())

    except RuntimeError:
        pass

    else:
        raise AssertionError("Broadening exceeded the two-attempt bound.")


# ----------------------------------------------------------------------
# Stopping-reason warnings
# ----------------------------------------------------------------------


def test_finalize_reports_posting_cap_stopping_reason():
    state = make_state(raw_count=20, relevant_count=0)
    state.update(assess_coverage(state))

    update = finalize_retrieval(state, make_settings(max_postings=20))

    joined = " ".join(update["retrieval_warnings"])

    assert "maximum" in joined

    assert "20 retained postings" in joined


def test_finalize_reports_tool_budget_stopping_reason():
    state = make_state(
        raw_count=20,
        relevant_count=0,
        tool_calls=30,
        attempts=[successful_attempt()],
    )
    state.update(assess_coverage(state))

    update = finalize_retrieval(state, make_settings())

    assert any(
        "tool-call" in warning and "exhausted" in warning
        for warning in update["retrieval_warnings"]
    )


def test_finalize_reports_broadening_attempts_exhausted():
    state = make_state(raw_count=20, relevant_count=0, retries=2)
    state.update(assess_coverage(state))

    update = finalize_retrieval(state, make_settings())

    assert any(
        "broadening attempts" in warning for warning in update["retrieval_warnings"]
    )


def test_finalize_reports_inference_budget_stopping_reason():
    state = make_state(
        raw_count=20,
        relevant_count=0,
        attempts=[successful_attempt()],
    )
    state["relevance_inference_statistics"] = {"remaining_calls": 0}
    state.update(assess_coverage(state))

    update = finalize_retrieval(state, make_settings())

    assert any(
        "relevance inference" in warning and "exhausted" in warning
        for warning in update["retrieval_warnings"]
    )


def test_finalize_target_met_reports_no_stopping_warning():
    state = make_state(raw_count=250, relevant_count=250)
    state.update(assess_coverage(state))

    assert state["retrieval_statistics"]["coverage"] == "target_met"

    update = finalize_retrieval(state, make_settings())

    assert not any("stopped" in warning for warning in update["retrieval_warnings"])


# ----------------------------------------------------------------------
# Partial-state preservation on reporting failure
# ----------------------------------------------------------------------


def test_guarded_reporting_failure_preserves_partial_research_state():
    # The live failure: the reporting node raises during brief
    # verification. The graph records a sanitized failure while
    # every earlier research result stays in the terminal state.
    prior_state = {
        "status": "running",
        "raw_postings": [{"posting_id": "adzuna:in:1"}],
        "relevance_decisions": [{"posting_id": "adzuna:in:1", "verdict": "uncertain"}],
        "retrieval_statistics": {"relevant_postings": 0},
        "market_intelligence": {"cohorts": {}},
    }

    def failing_reporting_node(state):
        raise EvidenceVerificationError(
            "Evidence catalog differs from trusted analytics."
        )

    update = guarded_execution(
        failing_reporting_node,
        prior_state,
        "generate_hiring_brief",
    )

    assert update["status"] == "failed"

    assert update["errors"] == [
        "generate_hiring_brief: EvidenceVerificationError. Operation failed safely."
    ]

    # The sanitized error carries no raw provider payload.
    assert "trusted analytics" not in update["errors"][0]

    # Simulated LangGraph terminal state: the guarded node update
    # merges over prior state, so research results survive.
    terminal = {**prior_state, **update}

    assert terminal["raw_postings"] == [{"posting_id": "adzuna:in:1"}]

    assert terminal["relevance_decisions"] == [
        {"posting_id": "adzuna:in:1", "verdict": "uncertain"}
    ]

    assert terminal["retrieval_statistics"] == {"relevant_postings": 0}

    assert terminal["market_intelligence"] == {"cohorts": {}}

    assert terminal["status"] == "failed"
