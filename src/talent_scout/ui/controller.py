"""Workspace controller: orchestrates execution, events and replay.

The controller is the single bridge between the Streamlit
application and the backend:

- Builds the real production graph (retrieval, analytics and
  brief generation enabled) per execution via a graph factory.
- Owns the :class:`ResearchWorker` lifecycle and consumes its
  events into the UI session.
- Resumes native LangGraph clarification interrupts on the
  original thread ID with ``Command(resume=...)``.
- Adapts terminal states into validated render results and
  exports brief artifacts through the validated backend export.
- Loads existing artifacts for offline inspection mode.

The controller itself contains no Streamlit calls: the
application passes a plain session object and a host state
mapping, which keeps the whole flow independently testable.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from talent_scout.analytics.export import export_intelligence_artifacts
from talent_scout.cli import export_retrieval_artifacts
from talent_scout.reporting.export import export_brief_artifacts
from talent_scout.ui import session as session_module
from talent_scout.ui.adapters import (
    adapt_partial_state,
    adapt_terminal_state,
    canonical_artifact_thread_id,
    load_brief_artifacts,
    load_source_postings,
)
from talent_scout.ui.events import (
    EVENT_COMPLETED,
    EVENT_FAILED,
    EVENT_INTERRUPT,
    EVENT_STAGE,
    EVENT_STATE,
    EventQueue,
)
from talent_scout.ui.worker import ResearchWorker

Defaults = Callable[[], Any]

logger = logging.getLogger(__name__)


class WorkspaceController:
    """One controller per UI session; no global mutable state."""

    def __init__(
        self,
        *,
        graph_factory: Callable[[], Any],
        artifact_root: Path = Path("artifacts"),
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._graph_factory = graph_factory
        self._artifact_root = Path(artifact_root)
        self._clock = clock

        self.worker: ResearchWorker | None = None
        self.events: EventQueue | None = None

    # ------------------------------------------------------------------
    # Execution lifecycle
    # ------------------------------------------------------------------

    def start_research(
        self,
        session: session_module.UISession,
        request: str,
    ) -> bool:
        """Start a background research run.

        Returns ``True`` when the run started; ``False`` when a
        submission is already active (duplicate-run prevention).
        """

        request = request.strip()

        if not request:
            return False

        if not session_module.can_submit(session):
            return False

        session.raw_request = request

        session_module.create_thread_id(session)

        # A fresh live run is never a historical replay: stale
        # artifact-inspection provenance and the previous run's
        # failure state must not leak into the new execution.
        session.replay = False
        session.replay_label = None
        session.sources = {}
        session.export_error = None
        session.partial_research = None

        self.events = EventQueue()

        self.worker = ResearchWorker(
            graph_factory=self._graph_factory,
            request=request,
            thread_id=session.thread_id,
            events=self.events,
        )

        session_module.mark_running(session, started_at=self._clock())

        self.worker.start()

        return True

    def resume_clarification(
        self,
        session: session_module.UISession,
        answers: list[str],
    ) -> bool:
        """Resume the paused graph on the original thread ID."""

        if self.worker is None or self.events is None:
            return False

        if session.execution != "awaiting_clarification":
            return False

        cleaned = [answer.strip() for answer in answers]

        if any(not answer for answer in cleaned):
            return False

        self.events.emit(
            "log",
            message=(
                f"Clarification round {session.clarification_round} "
                "answered; resuming on the original thread."
            ),
        )

        session_module.mark_running_from_clarification(session)

        self.worker.deliver_resume(cleaned)

        return True

    def request_cancellation(self, session: session_module.UISession) -> None:
        """Request cooperative cancellation of the active run.

        Valid while running or while parked at a clarification
        interrupt; an in-flight provider request may finish first.
        """

        if self.worker is None:
            return

        if session.execution in {"running", "awaiting_clarification"}:
            self.worker.request_stop()

    # ------------------------------------------------------------------
    # Event consumption (main thread only)
    # ------------------------------------------------------------------

    def consume_events(self, session: session_module.UISession) -> None:
        """Drain worker events into the UI session."""

        if self.events is None:
            return

        for event in self.events.drain():
            if event.kind == EVENT_STAGE:
                stage = event.payload.get("stage", "")

                status = event.payload.get("status")

                if stage and status:
                    session.stage_status[stage] = status

                if (
                    stage
                    and status == "completed"
                    and stage not in session.completed_stages
                    and stage not in {"Complete", "Limited", "Failed"}
                ):
                    session.completed_stages.append(stage)

                if stage and status == "failed" and stage in session.completed_stages:
                    session.completed_stages.remove(stage)

                session.stage = stage or session.stage

            elif event.kind == EVENT_STATE:
                session.live_metrics.update(event.payload)

            elif event.kind == "log":
                message = event.payload.get("message", "")

                if message and message not in session.log_lines:
                    session.log_lines.append(message)

            elif event.kind == EVENT_INTERRUPT:
                session_module.mark_awaiting_clarification(
                    session,
                    event.payload.get("questions", []),
                    round_number=event.payload.get("round", 0),
                )

            elif event.kind == EVENT_COMPLETED:
                session_module.mark_finished(session, finished_at=self._clock())

                self._finalize_result(session)

            elif event.kind == EVENT_FAILED:
                session_module.mark_finished(session, finished_at=self._clock())

                session.failure = event.payload.get("message")

                session.cancelled = bool(event.payload.get("cancelled"))

                if session.cancelled:
                    session.stage = "Cancelled"
                else:
                    # A live run that ended without a verified
                    # report is a failed execution; UNKNOWN is
                    # reserved for historical artifacts whose
                    # completion information is unavailable.
                    session.stage = "Failed"

                    session.execution_status = "failed"

                    self._preserve_partial_results(session)

                self.worker.events.close()

    def _preserve_partial_results(self, session: session_module.UISession) -> None:
        """Keep available research results after a failed run.

        Retrieval results, relevance assessments, market
        analytics, completed skill assessments and sanitized
        failure information stay inspectable. No provider
        request is restarted and nothing is presented as a
        verified hiring brief. The validated reporting inputs
        are also persisted to disk so a reporting failure can be
        reproduced offline from the saved state.
        """

        if self.worker is None or self.worker.result is None:
            return

        try:
            session.partial_research = adapt_partial_state(self.worker.result)

        except Exception:  # noqa: BLE001 - preservation must not crash the UI
            session.partial_research = None

        self._persist_reporting_inputs(session)

    def _persist_reporting_inputs(self, session: session_module.UISession) -> None:
        """Persist validated research inputs for offline reproduction.

        Reuses the existing atomic JSON persistence helper and the
        artifact directory conventions. The saved payload is the
        same validated research data the analytics and retrieval
        exports already store on disk; no credentials, prompts or
        provider payloads are added. The original thread ID is
        preserved and no unverified brief is exported as verified.
        """

        if self.worker is None or self.worker.result is None:
            return

        output = None

        try:
            from talent_scout.processing.persistence import atomic_write_json

            # The worker owns the canonical thread ID; the session
            # field may not be assigned yet when a run fails early.
            thread_id = session.thread_id or getattr(
                self.worker,
                "thread_id",
                "",
            )

            output = self._artifact_root / "failed_runs" / thread_id

            # The manifest is written first so a later payload
            # failure can never leave a thread directory without
            # its identity record.
            atomic_write_json(
                output / "manifest.json",
                {
                    "thread_id": thread_id,
                    "status": "reporting_failed",
                    "failure": session.failure,
                    "saved_at": datetime.now(UTC).isoformat(),
                },
            )

            atomic_write_json(
                output / "reporting_inputs.json",
                self.worker.result,
            )

        except (OSError, TypeError, ValueError):
            # Persistence must never turn a reporting failure
            # into a crash; in-memory partial research remains
            # available for the current session.
            logger.warning(
                "Failed reporting-input persistence could not be "
                "written for this session; partial research remains "
                "available in memory only.",
                exc_info=True,
            )

            if output is not None and output.is_dir() and not any(output.iterdir()):
                # Do not leave an anonymous empty thread directory
                # behind; the thread identity was never recorded.
                with contextlib.suppress(OSError):
                    output.rmdir()

    def _finalize_result(self, session: session_module.UISession) -> None:
        if self.worker is None or self.worker.result is None:
            return

        try:
            adapted = adapt_terminal_state(self.worker.result)

        except (KeyError, ValueError):
            session.failure = (
                "The run finished but the report could not be "
                "validated against the report schemas."
            )

            session.stage = "Failed"

            # A live run that ended without a verified report is
            # a failed execution; UNKNOWN is never shown for a
            # fresh terminal state.
            session.execution_status = "failed"

            self._preserve_partial_results(session)

            self.events.close()

            return

        session.result = adapted

        session.execution_status = adapted.get("execution_status")

        session.export_error = self._export_artifacts(session)

        self.events.close()

    def _export_artifacts(self, session: session_module.UISession) -> str | None:
        """Persist the full artifact trio for a finished live run.

        Every terminal research execution preserves its available
        validated research artifacts under its actual thread ID,
        matching the CLI export footprint. Export failures never
        invalidate the verified report (downloads still work from
        memory) but are recorded and surfaced, never swallowed
        silently.
        """

        result = self.worker.result

        assert result is not None

        thread_id = session.thread_id or getattr(self.worker, "thread_id", "")

        export_error: str | None = None

        try:
            artifact_dir = export_brief_artifacts(
                result,
                thread_id,
                root=self._artifact_root,
            )

            session.artifact_dir = str(artifact_dir)

        except (KeyError, ValueError, OSError):
            # Export failures do not invalidate the verified
            # report; downloads still work from memory.
            session.artifact_dir = None
            export_error = (
                "The verified report could not be saved to the "
                "local research archive; downloads remain available "
                "in this session."
            )

            logger.warning(
                "Brief artifact export failed for session %s",
                thread_id,
                exc_info=True,
            )

        for label, exporter in (
            ("retrieval", export_retrieval_artifacts),
            ("analytics", export_intelligence_artifacts),
        ):
            try:
                exporter(result, thread_id, root=self._artifact_root)

            except (KeyError, ValueError, OSError, TypeError):
                logger.warning(
                    "%s artifact export failed for session %s",
                    label,
                    thread_id,
                    exc_info=True,
                )

        return export_error

    # ------------------------------------------------------------------
    # Artifact inspection (offline replay)
    # ------------------------------------------------------------------

    def replay_candidates(self) -> list[tuple[str, str]]:
        return self._replay_candidates(self._artifact_root)

    def _replay_candidates(self, root: Path) -> list[tuple[str, str]]:
        from talent_scout.ui.adapters import list_replay_candidates

        return list_replay_candidates(root)

    def load_replay(
        self,
        session: session_module.UISession,
        thread_id: str,
    ) -> None:
        """Load an existing verified artifact directory read-only."""

        thread_id = canonical_artifact_thread_id(thread_id)

        directory = self._artifact_root / "briefs" / thread_id

        result = load_brief_artifacts(directory)

        session.result = result
        session.execution_status = result.get("execution_status")

        brief = result["hiring_brief"]

        session.raw_request = brief["run_notes"].get("original_request", "")

        # Historical artifacts may not carry an execution status;
        # surface that honestly instead of assuming completeness.
        if session.execution_status is None:
            session.execution_status = "unknown"

        sources = load_source_postings(self._artifact_root / "retrieval" / thread_id)

        session.sources = sources

        session.replay = True
        session.replay_label = thread_id
        session.artifact_dir = str(directory)

        session.execution = "finished"
        session.stage = "Complete"
        session.pending_questions = []
        session.failure = None
        session.export_error = None


def default_graph_factory() -> Any:
    """Build the real production research graph.

    Retrieval, analytics and brief generation are all enabled;
    provider clients come from the validated application
    settings exactly as the CLI uses them.
    """

    from talent_scout.graph.builder import build_graph

    return build_graph(
        enable_retrieval=True,
        enable_analytics=True,
        enable_brief=True,
    )
