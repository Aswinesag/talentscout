from talent_scout.graph.routing import (
    after_assessment,
    after_clarification,
)


def test_clear_request_routes_to_planning():
    state = {
        "status": "intake",
        "clarification_questions": [],
        "clarification_rounds": 0,
    }

    assert (
        after_assessment(
            state,
            max_rounds=2,
        )
        == "plan"
    )


def test_ambiguous_request_routes_to_clarification():
    state = {
        "status": "intake",
        "clarification_questions": ["Which engineering discipline?"],
        "clarification_rounds": 0,
    }

    assert (
        after_assessment(
            state,
            max_rounds=2,
        )
        == "clarify"
    )


def test_clarification_limit():
    state = {
        "status": "intake",
        "clarification_questions": ["Which engineering discipline?"],
        "clarification_rounds": 2,
    }

    assert (
        after_assessment(
            state,
            max_rounds=2,
        )
        == "unresolved"
    )


def test_failed_assessment_terminates():
    state = {
        "status": "failed",
    }

    assert (
        after_assessment(
            state,
            max_rounds=2,
        )
        == "end"
    )


def test_valid_clarification_routes_to_assessment():
    state = {
        "status": "clarifying",
    }

    assert after_clarification(state) == "assess"


def test_invalid_clarification_terminates():
    state = {
        "status": "needs_input",
    }

    assert after_clarification(state) == "end"
