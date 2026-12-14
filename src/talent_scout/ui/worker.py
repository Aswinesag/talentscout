"""Background execution worker for one research session.

The worker runs the real production LangGraph workflow in a
dedicated thread and communicates exclusively through a
thread-safe :class:`EventQueue`. It never touches Streamlit
rendering APIs or Streamlit session state.

Progress events come from ``graph.stream(..., stream_mode=
"updates")``: each completed graph node is a real event, and
node state updates carry the actual retrieval, relevance and
skill counts. No simulated progress is generated.

Cancellation is cooperative: the stop flag is checked between
graph node updates and while parked at a clarification
interrupt. An in-flight provider request must finish before the
stop takes effect; threads are never forcibly terminated.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from enum import Enum
from typing import Any

from langgraph.types import Command

from talent_scout.ui.events import (
    EVENT_COMPLETED,
    EVENT_FAILED,
    EVENT_INTERRUPT,
    EVENT_LOG,
    EVENT_STAGE,
    EVENT_STATE,
    EventQueue,
)

logger = logging.getLogger(__name__)


def _json_safe(value: Any) -> Any:
    """Convert one graph-state value to JSON-compatible data.

    Pydantic models are serialized with ``model_dump(mode="json")``;
    datetimes, dates, enums, sets and mappings are converted
    recursively. Nothing is invented or dropped silently: values
    with no faithful JSON representation degrade to their string
    form so persistence keeps a trace of the original.
    """

    if value is None or isinstance(value, (bool, int, float, str)):
        return value

    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    model_dump = getattr(value, "model_dump", None)

    if callable(model_dump):
        return _json_safe(model_dump(mode="json"))

    isoformat = getattr(value, "isoformat", None)

    if callable(isoformat):
        return _json_safe(isoformat())

    if isinstance(value, Enum):
        return _json_safe(value.value)

    if isinstance(value, (set, frozenset)):
        return sorted(_json_safe(item) for item in value)

    return str(value)


# Mapping from production graph node names to user-facing
# execution stages.
STAGE_BY_NODE = {
    "assess": "Assessing request",
    "clarify": "Awaiting clarification",
    "unresolved": "Assessing request",
    "plan": "Planning search",
    "initialize_retrieval": "Planning search",
    "retrieve_jobs": "Retrieving postings",
    "filter_relevance": "Filtering relevance",
    "assess_coverage": "Assessing coverage",
    "broaden_search": "Broadening search",
    "finalize_retrieval": "Assessing coverage",
    "analyze_market": "Analyzing market",
    "extract_skills": "Extracting skills",
    "finalize_intelligence": "Analyzing market",
    "generate_hiring_brief": "Synthesizing brief",
}

# Metrics surfaced from real graph state updates.
METRIC_KEYS = (
    "status",
    "relevant_postings",
    "occupational_postings",
    "relevance_decisions",
    "relevance_model_calls",
    "search_attempts",
    "tool_calls_used",
    "skill_assessments",
    "retrieval_statistics",
    "relevance_inference_statistics",
    "skill_inference_statistics",
    "retrieval_warnings",
    "active_lookback_days",
    "clarification_history",
)


class ResearchWorker:
    """One background graph execution for one UI session."""

    def __init__(
        self,
        *,
        graph_factory: Callable[[], Any],
        request: str,
        thread_id: str,
        events: EventQueue,
    ) -> None:
        self._graph_factory = graph_factory
        self._request = request
        self._thread_id = thread_id
        self.events = events

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._resume_event = threading.Event()
        self._resume_answers: list[str] | None = None
        self._lock = threading.Lock()

        #: Merged graph state accumulated from real node updates.
        self.state: dict[str, Any] = {}

        #: Lifecycle status per user-facing stage
        #: (running | completed | failed | skipped).
        self.stage_status: dict[str, str] = {}

        #: Payload of the currently pending native interrupt.
        self.interrupt_payload: dict[str, Any] | None = None

        #: Terminal result extracted from the merged state.
        self.result: dict[str, Any] | None = None

        self.failure: str | None = None

    @property
    def thread_id(self) -> str:
        """Canonical thread ID of the managed graph execution."""

        return self._thread_id

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("Worker already started.")

        self._thread = threading.Thread(
            target=self._run,
            name=f"talentscout-worker-{self._thread_id[:8]}",
            daemon=True,
        )

        self._thread.start()

    def request_stop(self) -> None:
        """Request cooperative cancellation.

        Takes effect between graph node updates or while parked
        at an interrupt; an in-flight provider invocation must
        finish first.
        """

        self._stop.set()

    @property
    def stop_requested(self) -> bool:
        return self._stop.is_set()

    def is_alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    # ------------------------------------------------------------------
    # Clarification resume
    # ------------------------------------------------------------------

    def deliver_resume(self, answers: list[str]) -> None:
        """Supply answers for the pending clarification interrupt."""

        with self._lock:
            if self.interrupt_payload is None:
                raise RuntimeError("No clarification is pending.")

            self._resume_answers = list(answers)
            self.interrupt_payload = None

        self._resume_event.set()

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def _run(self) -> None:
        try:
            self._execute()

        except Exception as exc:  # noqa: BLE001 - worker boundary
            # Provider exceptions are sanitized by the backend
            # clients; the type name keeps the message bounded.
            self.failure = f"{type(exc).__name__}: {exc}"[:300]

            logger.error("Worker failed: %s", type(exc).__name__)

            self.events.emit(
                EVENT_FAILED,
                message=self.failure,
                stage="Failed",
            )

    def _execute(self) -> None:
        graph = self._graph_factory()

        config = {"configurable": {"thread_id": self._thread_id}}

        graph_input: Any = {"raw_request": self._request}

        # LangGraph retains graph input keys in its state even when
        # no node re-emits them. The worker mirror must match the
        # real state: terminal artifact verification reads the
        # original request from the merged state.
        self.state.update(dict(graph_input))

        while True:
            if self._stop.is_set():
                self._emit_cancelled()
                return

            interrupted = None

            for chunk in graph.stream(
                graph_input,
                config,
                stream_mode="updates",
            ):
                if self._stop.is_set():
                    self._emit_cancelled()
                    return

                interrupted = self._consume(chunk) or interrupted

            if interrupted is not None:
                self.interrupt_payload = dict(interrupted)

                self.events.emit(
                    EVENT_INTERRUPT,
                    questions=list(interrupted.get("questions", [])),
                    round=interrupted.get("round", 0),
                )

                answers = self._wait_for_resume()

                if answers is None:
                    self._emit_cancelled()
                    return

                graph_input = Command(resume=answers)

                continue

            # The stream completed without an interrupt: the
            # execution reached a terminal state.
            self._emit_terminal()
            return

    def _consume(self, chunk: dict[str, Any]) -> dict[str, Any] | None:
        """Consume one streamed node update. Returns interrupt payload."""

        if "__interrupt__" in chunk:
            interrupts = chunk["__interrupt__"]

            if interrupts:
                return interrupts[0].value

            return None

        for node_name, update in chunk.items():
            if not isinstance(update, dict):
                continue

            # Graph state may carry pydantic models, datetimes or
            # enums (for example the raw SearchPlan). Convert every
            # node update to plain JSON-compatible data so the
            # terminal state can always be serialized for artifact
            # persistence without losing thread identity.
            self.state.update({key: _json_safe(value) for key, value in update.items()})

            stage = STAGE_BY_NODE.get(node_name)

            if stage is not None:
                # A graph node that returns a failure payload must
                # never advance its stage to completed.
                if update.get("errors"):
                    self._mark_stage(stage, "failed")

                elif node_name == "extract_skills" and self._skills_skipped(update):
                    # Skill extraction with zero eligible postings
                    # is a skip, not a completion: no provider work
                    # was required or performed for this stage.
                    self._mark_stage(stage, "skipped")

                else:
                    self._mark_stage(stage, "completed")

                self.events.emit(
                    EVENT_STAGE,
                    stage=stage,
                    node=node_name,
                    status=self.stage_status[stage],
                )

            self.events.emit(EVENT_STATE, **self._metrics())

            errors = update.get("errors")

            if errors:
                self.events.emit(EVENT_LOG, message="; ".join(errors))

        return None

    @staticmethod
    def _skills_skipped(update: dict[str, Any]) -> bool:
        statistics = update.get("skill_inference_statistics")

        if not isinstance(statistics, dict):
            return False

        assessments = update.get("skill_assessments")

        return (
            statistics.get("logical_invocations", 0) == 0
            and statistics.get("requests_admitted", 0) == 0
            and not assessments
        )

    def _mark_stage(self, stage: str, status: str) -> None:
        self.stage_status[stage] = status

    def _metrics(self) -> dict[str, Any]:
        metrics = {}

        for key in METRIC_KEYS:
            value = self.state.get(key)

            if value is not None:
                metrics[key] = value

        return metrics

    def _wait_for_resume(self) -> list[str] | None:
        """Park until clarification answers arrive or stop is requested."""

        while True:
            if self._stop.is_set():
                return None

            with self._lock:
                if self._resume_answers is not None:
                    answers = self._resume_answers
                    self._resume_answers = None

                    return answers

            self._resume_event.wait(timeout=0.2)

            self._resume_event.clear()

    def _emit_cancelled(self) -> None:
        self.failure = (
            "Execution cancelled after the current graph node "
            "completed. Any in-flight provider request was allowed "
            "to finish."
        )

        self.events.emit(
            EVENT_FAILED,
            message=self.failure,
            stage="Failed",
            cancelled=True,
        )

    def _emit_terminal(self) -> None:
        result = {
            key: value
            for key, value in self.state.items()
            if key
            in {
                "hiring_brief",
                "evidence_catalog",
                "brief_selection",
                "synthesis_statistics",
                "brief_verification",
                "brief_status",
                "execution_status",
                "model_allocation",
                "market_intelligence",
                "status",
                "errors",
                "clarification_history",
                "search_plan",
                "search_attempts",
                "assumptions",
                "raw_request",
                "retrieval_statistics",
                "relevance_inference_statistics",
                "skill_inference_statistics",
                "stage_timings",
                "relevance_decisions",
                "relevant_postings",
                "occupational_postings",
                "raw_postings",
                "cohort_statistics",
                "skill_assessments",
            }
        }

        self.result = result

        brief_status = result.get("brief_status")

        if brief_status == "verified":
            execution_status = result.get("execution_status", "complete")

            stage = {
                "complete": "Complete",
                "limited": "Limited",
            }.get(execution_status, "Limited")

            self.events.emit(EVENT_STAGE, stage=stage, node="terminal")

            self.events.emit(
                EVENT_COMPLETED,
                execution_status=execution_status,
                brief_status=brief_status,
            )

            return

        errors = list(result.get("errors", []))

        failed_stage = next(
            (
                stage
                for stage, status in reversed(self.stage_status.items())
                if status == "failed"
            ),
            None,
        )

        self.failure = "; ".join(errors) or (
            "The research run ended without a verified report."
        )

        self.events.emit(
            EVENT_FAILED,
            message=self.failure,
            stage="Failed",
            failed_stage=failed_stage,
            errors=errors,
        )
