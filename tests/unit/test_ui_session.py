"""Unit tests for UI session state isolation and lifecycle."""

from uuid import UUID

from talent_scout.ui import session as session_module


def test_get_session_creates_independent_sessions_per_store():
    first_store: dict = {}
    second_store: dict = {}

    first = session_module.get_session(first_store)
    second = session_module.get_session(second_store)

    assert first is not second
    assert first.session_id != second.session_id
    assert first.thread_id != second.thread_id

    first.raw_request = "Backend Developer in London"

    assert second.raw_request == ""


def test_thread_ids_are_canonical_uuids():
    store: dict = {}

    session = session_module.get_session(store)

    parsed = UUID(session.thread_id)

    assert str(parsed) == session.thread_id


def test_new_sessions_do_not_share_mutables():
    first_store: dict = {}
    second_store: dict = {}

    first = session_module.get_session(first_store)
    second = session_module.get_session(second_store)

    first.completed_stages.append("Retrieving postings")
    first.live_metrics["relevant_postings"] = 5

    assert second.completed_stages == []
    assert second.live_metrics == {}


def test_duplicate_submission_prevented_while_active():
    session = session_module.UISession()

    assert session_module.can_submit(session)

    session_module.mark_running(session, started_at=1.0)

    assert not session_module.can_submit(session)

    session_module.mark_awaiting_clarification(
        session,
        ["Which city?"],
        round_number=1,
    )

    assert not session_module.can_submit(session)

    session_module.mark_finished(session, finished_at=2.0)

    assert session_module.can_submit(session)


def test_reset_for_new_research_clears_replay_and_report_state():
    session = session_module.UISession()

    session.raw_request = "Old request"
    session.result = {"hiring_brief": {}}
    session.execution_status = "limited"
    session.sources = {"adzuna:us:1": {}}
    session.replay = True
    session.replay_label = "some-thread"
    session.failure = "old failure"
    session.completed_stages = ["Retrieving postings"]

    new_thread = session_module.reset_for_new_research(session)

    assert UUID(new_thread)

    assert session.thread_id == new_thread
    assert session.raw_request == ""
    assert session.execution == "idle"
    assert session.result is None
    assert session.execution_status is None
    assert session.sources == {}
    assert session.replay is False
    assert session.replay_label is None
    assert session.failure is None
    assert session.completed_stages == []
    assert session.stage == "Ready"


def test_clarification_marks_clear_pending_questions():
    session = session_module.UISession()

    session_module.mark_awaiting_clarification(
        session,
        ["Which seniority level?"],
        round_number=2,
    )

    assert session.execution == "awaiting_clarification"
    assert session.pending_questions == ["Which seniority level?"]
    assert session.clarification_round == 2

    session_module.mark_running_from_clarification(session)

    assert session.execution == "running"
    assert session.pending_questions == []
