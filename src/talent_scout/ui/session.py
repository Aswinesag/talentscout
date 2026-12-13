"""Session state for the research workspace.

All per-user state lives in one :class:`UISession` object stored
under a single key in the host's state mapping (Streamlit's
``st.session_state`` in production; a plain dict in tests).
Streamlit creates an independent state mapping per browser
session, so two users never share a session object, graph,
checkpointer or worker.

The session tracks: canonical thread UUID, original request,
execution lifecycle, pending clarification, clarification
history, execution events, worker lifecycle, terminal result and
artifact paths. Provider calls never start automatically: a
research run begins only through an explicit user action.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

SESSION_KEY = "talentscout_session"


@dataclass
class UISession:
    """Complete state of one research workspace session."""

    session_id: str = field(default_factory=lambda: str(uuid4()))
    thread_id: str = ""
    raw_request: str = ""

    #: execution: idle | running | awaiting_clarification | finished
    execution: str = "idle"

    stage: str = "Ready"
    started_at: float | None = None
    finished_at: float | None = None

    pending_questions: list[str] = field(default_factory=list)
    clarification_round: int = 0

    #: Stage labels of completed stages, in order.
    completed_stages: list[str] = field(default_factory=list)

    #: Explicit stage lifecycle: stage label -> running |
    #: completed | failed | skipped. A graph node returning a
    #: failure payload never leaves its stage completed.
    stage_status: dict[str, str] = field(default_factory=dict)

    #: Live metrics merged from real graph state updates.
    live_metrics: dict[str, Any] = field(default_factory=dict)

    log_lines: list[str] = field(default_factory=list)

    #: Terminal adapted result (validated artifact-shaped dict).
    result: dict[str, Any] | None = None

    #: Artifact directory for the current run, when exported.
    artifact_dir: str | None = None

    #: Artifact inspection mode (offline replay) flag.
    replay: bool = False

    #: Labels for the report header (set in replay mode).
    replay_label: str | None = None

    #: Backend execution status: complete | limited | failed, or
    #: None when the run has not produced a status yet.
    execution_status: str | None = None

    #: Normalized source postings for evidence inspection.
    sources: dict[str, Any] = field(default_factory=dict)

    failure: str | None = None
    cancelled: bool = False

    #: Preserved partial research results for a run that ended
    #: without a verified report. Never presented as a verified
    #: brief; inspection only.
    partial_research: dict[str, Any] | None = None

    #: Sanitized description of an artifact export failure, when
    #: the verified report could not be written to disk. Surfaced
    #: in the UI instead of being swallowed silently.
    export_error: str | None = None

    # Non-serialized runtime handles (worker, queue, graph,
    # checkpointer) are attached by the controller and are
    # intentionally not part of the dataclass field contract.


def create_thread_id(session: UISession) -> str:
    """Assign a fresh canonical thread UUID to the session."""

    session.thread_id = str(uuid4())

    return session.thread_id


def get_session(store: dict) -> UISession:
    """Return the session for this store, creating it if needed."""

    session = store.get(SESSION_KEY)

    if session is None:
        session = UISession()

        create_thread_id(session)

        store[SESSION_KEY] = session

    return session


def reset_for_new_research(session: UISession) -> str:
    """Reset execution state and mint a fresh thread ID.

    The previous run's report stays available via
    ``session.result`` until a new run completes; execution
    progress, clarification and worker state are cleared.
    """

    session.raw_request = ""
    session.execution = "idle"
    session.stage = "Ready"
    session.started_at = None
    session.finished_at = None
    session.pending_questions = []
    session.clarification_round = 0
    session.completed_stages = []
    session.stage_status = {}
    session.live_metrics = {}
    session.log_lines = []
    session.result = None
    session.artifact_dir = None
    session.execution_status = None
    session.sources = {}
    session.replay = False
    session.replay_label = None
    session.failure = None
    session.cancelled = False
    session.partial_research = None
    session.export_error = None

    return create_thread_id(session)


def can_submit(session: UISession) -> bool:
    """A submission is possible only when nothing is active.

    Prevents duplicate graph executions caused by Streamlit
    reruns: while a worker is running or clarification is
    pending, new submissions are refused.
    """

    return session.execution in {"idle", "finished"}


def mark_running(session: UISession, *, started_at: float) -> None:
    session.execution = "running"
    session.stage = "Assessing request"
    session.started_at = started_at
    session.finished_at = None
    session.failure = None
    session.cancelled = False


def mark_awaiting_clarification(
    session: UISession,
    questions: list[str],
    *,
    round_number: int,
) -> None:
    session.execution = "awaiting_clarification"
    session.stage = "Awaiting clarification"
    session.pending_questions = list(questions)
    session.clarification_round = round_number


def mark_running_from_clarification(session: UISession) -> None:
    session.execution = "running"
    session.stage = "Planning search"
    session.pending_questions = []


def mark_finished(session: UISession, *, finished_at: float) -> None:
    session.execution = "finished"
    session.finished_at = finished_at
    session.pending_questions = []
