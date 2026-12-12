from types import SimpleNamespace
from unittest.mock import Mock

from talent_scout.processing.search_recovery import (
    execute_fallback_query,
)


def make_session():
    return SimpleNamespace(
        remaining_calls=5,
        fatal_error=None,
        postings=[],
        max_postings=100,
        tool_calls=0,
        attempts=[],
    )


def make_candidate():
    candidate = Mock()

    candidate.as_dict.return_value = {
        "title": "Software Engineer",
        "page": 1,
    }

    return candidate


def test_fallback_executes_approved_candidate():
    session = make_session()
    tool = Mock()

    def invoke(args):
        session.tool_calls += 1
        session.attempts.append(args)

        return '{"status":"success","new_unique_count":10}'

    tool.invoke.side_effect = invoke

    assert execute_fallback_query(
        tool,
        session,
        [make_candidate()],
    )

    tool.invoke.assert_called_once_with(
        {
            "title": "Software Engineer",
            "page": 1,
        }
    )


def test_fallback_respects_exhausted_budget():
    session = make_session()
    session.remaining_calls = 0

    tool = Mock()

    assert not execute_fallback_query(
        tool,
        session,
        [make_candidate()],
    )

    tool.invoke.assert_not_called()


def test_fallback_respects_fatal_error():
    session = make_session()
    session.fatal_error = "Authentication failure."

    tool = Mock()

    assert not execute_fallback_query(
        tool,
        session,
        [make_candidate()],
    )

    tool.invoke.assert_not_called()


def test_fallback_respects_posting_cap():
    session = make_session()
    session.max_postings = 1
    session.postings = [object()]

    tool = Mock()

    assert not execute_fallback_query(
        tool,
        session,
        [make_candidate()],
    )

    tool.invoke.assert_not_called()


def test_fallback_requires_candidates():
    session = make_session()
    tool = Mock()

    assert not execute_fallback_query(
        tool,
        session,
        [],
    )

    tool.invoke.assert_not_called()


def test_fallback_counts_tool_validation_failure():
    session = make_session()
    tool = Mock()

    tool.invoke.side_effect = ValueError("Invalid query.")

    assert not execute_fallback_query(
        tool,
        session,
        [make_candidate()],
    )

    assert session.tool_calls == 1
