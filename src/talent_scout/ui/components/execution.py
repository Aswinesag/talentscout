"""Live execution trace: real stage, real metrics, honest gaps.

Every value displayed comes from graph state updates streamed by
the worker. When granular progress is unavailable the component
shows an indeterminate activity indicator instead of invented
percentages.
"""

from __future__ import annotations

import time

import streamlit as st

from talent_scout.ui import presentation
from talent_scout.ui import session as session_module
from talent_scout.ui.controller import WorkspaceController

TERMINAL_STAGES = {"Complete", "Limited", "Failed", "Cancelled"}


def _metric_label(value: int | None) -> str:
    return str(value) if value is not None else "Not yet available"


def _count_of(value: object) -> int | None:
    if isinstance(value, list):
        return len(value)

    return None


def render_execution(
    session: session_module.UISession,
    controller: WorkspaceController,
) -> None:
    left, right = st.columns([3, 1])

    with left:
        # Plain-language stage presentation. A stage label is not
        # an execution status and is never rendered as one.
        st.markdown(f"**{session.stage}**")

        description = presentation.stage_description(session.stage)

        if description:
            st.write(description)

    with right:
        if session.execution == "running" and st.button(
            "Request cancellation",
            key="ts_cancel_run",
        ):
            controller.request_cancellation(session)

    if session.cancelled:
        st.warning(
            "Cancellation requested. An in-flight provider request may "
            "need to finish before the run stops; threads are never "
            "forcibly terminated."
        )

    if session.execution == "running":
        st.markdown(
            '<p class="ts-kicker">RUNNING &mdash; INDEFINITE PROGRESS, '
            "REPORTED FROM REAL GRAPH EVENTS</p>",
            unsafe_allow_html=True,
        )

    metrics = session.live_metrics

    if metrics:
        relevance = _count_of(metrics.get("relevance_decisions"))
        skills = _count_of(metrics.get("skill_assessments"))

        columns = st.columns(4)

        relevant = _count_of(metrics.get("relevant_postings"))
        attempts = _count_of(metrics.get("search_attempts")) or metrics.get(
            "tool_calls_used"
        )

        cells = [
            ("Relevant postings", _metric_label(relevant)),
            ("Relevance assessments", _metric_label(relevance)),
            ("Skill assessments", _metric_label(skills)),
            ("Retrieval attempts", _metric_label(attempts)),
        ]

        for column, (label, value) in zip(
            columns,
            cells,
            strict=True,
        ):
            column.metric(label, value)

    if session.execution == "running":
        st.caption(
            "Live provider inference can take several minutes under "
            "configured quotas. This indicator reports actual events "
            "only; no synthetic progress is shown."
        )

    if session.started_at is not None and session.stage not in TERMINAL_STAGES:
        elapsed = max(0.0, time.time() - session.started_at)

        st.caption(f"Elapsed: {elapsed:.0f}s")

    if session.completed_stages:
        with st.expander("Completed stages", expanded=False):
            st.write(" \u2192 ".join(session.completed_stages))

    with st.expander("Effective research configuration", expanded=False):
        from talent_scout.config import get_settings

        st.caption(
            "Operational parameters that shaped this research run. "
            "Credentials are never displayed."
        )

        for label, value in presentation.configuration_rows(get_settings()).items():
            st.write(f"{label}: {value}")

    if session.stage_status:
        with st.expander("Technical stage detail", expanded=False):
            for stage, status in session.stage_status.items():
                st.write(f"{stage} — {status}")

    if session.log_lines:
        with st.expander("Event log", expanded=False):
            for line in session.log_lines:
                st.markdown(f"- {line}")

    if session.failure and session.execution == "finished":
        from talent_scout.ui.adapters import humanize_failure

        partial = session.partial_research or {}

        human_message = partial.get("human_message") or humanize_failure(
            [session.failure]
        )

        st.error(human_message)

        if partial.get("zero_match_message"):
            st.info(partial["zero_match_message"])

        with st.expander("Developer inspection (sanitized diagnostics)"):
            for line in session.log_lines:
                st.code(line)

            st.code(session.failure)
