"""Inspection of preserved partial research results.

Rendered only when a run ended without a verified hiring
brief. Every value comes from the preserved graph state; the
view never presents partial data as a verified report and
never restarts provider requests.
"""

from __future__ import annotations

import streamlit as st


def render_partial_research(partial: dict, *, page: str) -> None:
    if not partial:
        st.info(
            "No research results are available for this run yet. "
            "Start a new research run or open an artifact in "
            "inspection mode."
        )

        return

    message = partial.get("human_message")

    if message:
        st.error(message)

    zero_match = partial.get("zero_match_message")

    if zero_match:
        st.info(zero_match)

    if page in {"Research overview", "Execution progress"}:
        _render_summary(partial)

    if page == "Run notes":
        _render_run_notes(partial)


def _render_summary(partial: dict) -> None:
    st.subheader("Preserved research results")

    st.caption(
        "These are partial research results from an incomplete run. "
        "They are not a verified hiring brief."
    )

    statistics = partial.get("retrieval_statistics") or {}

    retained = partial.get("retained_postings")

    columns = st.columns(4)

    cells = [
        (
            "Retained postings",
            str(retained) if retained is not None else "Not available",
        ),
        (
            "Confirmed matches",
            str(statistics.get("relevant_postings", "Not available")),
        ),
        (
            "Relevance assessments",
            str(statistics.get("completed_assessments", "Not available")),
        ),
        (
            "Failed / pending assessments",
            "{}/{}".format(
                statistics.get("failed_assessments", "?"),
                statistics.get("pending_assessments", "?"),
            ),
        ),
    ]

    for column, (label, value) in zip(columns, cells, strict=False):
        column.metric(label, value)

    decisions = partial.get("relevance_decisions") or []

    if decisions:
        with st.expander("Relevance assessments", expanded=False):
            for record in decisions:
                st.write(
                    "- {title} — {company}: {verdict} ({execution_status})".format(
                        title=record.get("title", "Untitled posting"),
                        company=record.get("company", "Unknown employer"),
                        verdict=record.get("verdict") or "unknown",
                        execution_status=record.get("execution_status") or "unknown",
                    )
                )

    if not decisions and not statistics:
        st.caption("No assessment records were preserved for this run.")

    if partial.get("market_intelligence"):
        st.caption(
            "Market analytics completed before the reporting failure "
            "and are preserved in this run's data."
        )

    if partial.get("errors"):
        with st.expander("Developer inspection (sanitized diagnostics)"):
            for error in partial["errors"]:
                st.code(error)


def _render_run_notes(partial: dict) -> None:
    st.subheader("Research run notes (partial run)")

    request = partial.get("raw_request")

    if request:
        st.markdown(f"**Original request:** {request}")

    for title, key in (
        ("Search assumptions", "assumptions"),
        ("Retrieval warnings", "retrieval_warnings"),
    ):
        entries = partial.get(key) or []

        if entries:
            st.markdown(f"**{title}**")

            for entry in entries:
                st.markdown(f"- {entry}")

    attempts = partial.get("search_attempts") or []

    if attempts:
        st.markdown("**Search attempts**")

        for attempt in attempts:
            if isinstance(attempt, dict):
                st.markdown(
                    "- {title} in {location}: {status}".format(
                        title=attempt.get("title", "?"),
                        location=attempt.get("location", "?"),
                        status=attempt.get("status", "?"),
                    )
                )
