"""Integration tests: worker and controller against the real graph.

The production LangGraph is driven with a deterministic scripted
model at the provider boundary (the same pattern as the existing
graph integration tests). No live provider calls are made.
"""

import time
from types import SimpleNamespace

from talent_scout.graph.builder import build_graph
from talent_scout.schemas.clarification import IntakeResult
from talent_scout.schemas.request import HiringRequest
from talent_scout.schemas.search import TitleProposal
from talent_scout.ui import session as session_module
from talent_scout.ui.controller import WorkspaceController
from talent_scout.ui.events import (
    EVENT_COMPLETED,
    EVENT_FAILED,
    EVENT_INTERRUPT,
    EVENT_STAGE,
    EventQueue,
)
from talent_scout.ui.worker import ResearchWorker


class ScriptedModel:
    """Deterministic model double used only at the LLM boundary."""

    def __init__(self, results):
        self.results = iter(results)

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages):
        result = next(self.results)

        if isinstance(result, Exception):
            raise result

        return result


def make_intake(clear: bool) -> IntakeResult:
    return IntakeResult(
        request=HiringRequest(
            role=("Software Engineer" if clear else "Engineer"),
            location=("Austin" if clear else "Texas"),
            country_code="us",
            seniority=None,
            work_mode=None,
            currency=None,
            details=[],
        ),
        questions=(
            []
            if clear
            else [
                "Which engineering discipline?",
                "Which city or statewide scope?",
            ]
        ),
        assumptions=[],
    )


def graph_for(*results):
    settings = SimpleNamespace(
        max_clarification_rounds=2,
        search_lookback_days=30,
        search_target_postings=250,
        search_min_postings=50,
        relevance_tokens_per_minute=6000,
        relevance_requests_per_minute=20,
        relevance_max_wait_seconds=120.0,
        groq_model="test-primary",
        skill_model="",
        synthesis_model="",
    )

    settings.resolved_relevance_model = lambda: "test-primary"
    settings.resolved_skill_model = lambda: "test-primary"
    settings.resolved_synthesis_model = lambda: "test-primary"

    return build_graph(
        settings=settings,
        llm=ScriptedModel(results),
    )


def wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        if predicate():
            return True

        time.sleep(0.01)

    return False


def wait_for_session(controller, session, predicate, timeout=10.0):
    """Wait while draining worker events into the session."""

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        controller.consume_events(session)

        if predicate():
            return True

        time.sleep(0.01)

    controller.consume_events(session)

    return False


def test_worker_streams_stages_and_resumes_native_interrupt():
    events = EventQueue()

    worker = ResearchWorker(
        graph_factory=lambda: graph_for(
            make_intake(False),
            make_intake(True),
            TitleProposal(title_variants=[]),
        ),
        request="Engineer in Texas",
        thread_id="2f0c6e1e-1111-4a2a-9be7-9d5f89f3f9d3",
        events=events,
    )

    worker.start()

    interrupt_seen = wait_until_interrupt(events)

    assert interrupt_seen

    assert worker.interrupt_payload is not None

    assert worker.interrupt_payload["kind"] == "clarification"

    worker.deliver_resume(["Software engineering", "Austin"])

    assert wait_until(lambda: worker.result is not None), (
        "worker did not reach a terminal state"
    )

    worker.join(timeout=5)

    assert worker.result["status"] == "ready"

    assert worker.result.get("clarification_history") or worker.result.get(
        "clarification_rounds"
    )


def wait_until_interrupt(events: EventQueue) -> bool:
    deadline = time.monotonic() + 10.0

    while time.monotonic() < deadline:
        for event in events.drain():
            if event.kind == EVENT_INTERRUPT:
                return True

        time.sleep(0.01)

    return False


def test_controller_full_lifecycle_with_native_clarification():
    controller = WorkspaceController(
        graph_factory=lambda: graph_for(
            make_intake(False),
            make_intake(True),
            TitleProposal(title_variants=[]),
        ),
    )

    session = session_module.UISession()

    assert controller.start_research(session, "Engineer in Texas")

    original_thread = session.thread_id

    assert session.execution == "running"

    # Duplicate submission is refused while a run is active.
    assert not controller.start_research(session, "Another request")

    assert wait_for_session(
        controller,
        session,
        lambda: session.execution == "awaiting_clarification",
    )

    assert session.pending_questions == [
        "Which engineering discipline?",
        "Which city or statewide scope?",
    ]

    assert session.thread_id == original_thread

    assert not controller.resume_clarification(session, ["", "Austin"])

    assert session.execution == "awaiting_clarification"

    assert controller.resume_clarification(
        session,
        ["Software engineering", "Austin"],
    )

    assert wait_for_session(
        controller,
        session,
        lambda: session.execution == "finished",
    )

    assert session.thread_id == original_thread

    # The brief-less clarify graph terminates without a verified
    # report payload. Phase 6.2 correction: a live terminal run
    # without a verified report is always a failed execution —
    # UNKNOWN is reserved for historical artifacts whose
    # completion information is genuinely unavailable.
    assert session.execution_status == "failed"

    assert not session.cancelled


def test_controller_supports_multiple_clarification_rounds():
    controller = WorkspaceController(
        graph_factory=lambda: graph_for(
            make_intake(False),
            make_intake(False),
            make_intake(True),
            TitleProposal(title_variants=[]),
        ),
    )

    session = session_module.UISession()

    assert controller.start_research(session, "Engineer in Texas")

    assert wait_for_session(
        controller,
        session,
        lambda: session.execution == "awaiting_clarification",
    )

    assert controller.resume_clarification(
        session,
        ["Software engineering", "Texas"],
    )

    assert wait_for_session(
        controller,
        session,
        lambda: session.execution == "awaiting_clarification",
    )

    assert session.clarification_round == 2

    assert controller.resume_clarification(
        session,
        ["Software engineering", "Austin"],
    )

    assert wait_for_session(
        controller,
        session,
        lambda: session.execution == "finished",
    )


def test_cancellation_at_interrupt_reports_honest_state():
    controller = WorkspaceController(
        graph_factory=lambda: graph_for(make_intake(False)),
    )

    session = session_module.UISession()

    assert controller.start_research(session, "Engineer in Texas")

    assert wait_for_session(
        controller,
        session,
        lambda: session.execution == "awaiting_clarification",
    )

    controller.request_cancellation(session)

    assert wait_for_session(
        controller,
        session,
        lambda: session.execution == "finished",
    )

    assert session.cancelled

    assert "in-flight provider request" in (session.failure or "")


def test_worker_failure_is_sanitized_and_evented():
    events = EventQueue()

    def failing_factory():
        raise RuntimeError("provider exploded with secret-value-123")

    worker = ResearchWorker(
        graph_factory=failing_factory,
        request="Engineer in Texas",
        thread_id="3a0c6e1e-2222-4a2a-9be7-9d5f89f3f9d3",
        events=events,
    )

    worker.start()

    assert wait_until(lambda: worker.failure is not None)

    worker.join(timeout=5)

    events_now = events.drain()

    failed = [event for event in events_now if event.kind == EVENT_FAILED]

    assert len(failed) == 1

    assert "RuntimeError" in failed[0].payload["message"]

    assert len(failed[0].payload["message"]) <= 300


def test_event_ordering_stage_before_state_updates():
    events = EventQueue()

    worker = ResearchWorker(
        graph_factory=lambda: graph_for(
            make_intake(False),
            make_intake(True),
            TitleProposal(title_variants=[]),
        ),
        request="Engineer in Texas",
        thread_id="4a0c6e1e-3333-4a2a-9be7-9d5f89f3f9d3",
        events=events,
    )

    worker.start()

    interrupt = wait_until_interrupt(events)

    assert interrupt

    worker.deliver_resume(["Software engineering", "Austin"])

    assert wait_until(lambda: worker.result is not None)

    worker.join(timeout=5)

    remaining = events.drain()

    stage_indices = [
        index for index, event in enumerate(remaining) if event.kind == EVENT_STAGE
    ]

    completed_indices = [
        index
        for index, event in enumerate(remaining)
        if event.kind in {EVENT_COMPLETED, EVENT_FAILED}
    ]

    # Terminal events arrive after at least one stage event.
    if completed_indices:
        assert min(completed_indices) > min(stage_indices)

    # Sequences are strictly increasing across all events.
    sequences = [event.sequence for event in remaining]

    assert sequences == sorted(sequences)
