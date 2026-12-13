"""Research run notes: request, clarifications, assumptions, limitations."""

from __future__ import annotations

import json

import streamlit as st

from talent_scout.ui import presentation
from talent_scout.ui.view_models import ReportViewModel


def _synthesis_label(method: str) -> str:
    labels = {
        "llm_verified": "Verified model synthesis",
        "deterministic_fallback": (
            "Verified deterministic summary (model synthesis was "
            "unavailable; the report remains verified)"
        ),
    }

    return labels.get(method, method.replace("_", " "))


def _coverage_label(coverage: str | None) -> str:
    return presentation.coverage_label(coverage)


def _json_block(payload: object) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, default=str)


def render_run_notes(vm: ReportViewModel) -> None:
    st.subheader("Research run notes")

    run_notes = vm.run_notes

    left, right = st.columns(2)

    with left:
        st.markdown("**Original hiring request**")

        st.write(
            run_notes.get("original_request")
            or "The original request was not recorded in this artifact."
        )

    with right:
        st.markdown("**Synthesis method**")

        st.write(_synthesis_label(vm.synthesis_method))

    clarifications = run_notes.get("clarifications", [])

    st.markdown("**Clarification questions and answers**")

    if clarifications:
        for round_entry in clarifications if isinstance(clarifications, list) else []:
            st.json(round_entry, expanded=True)

    else:
        st.write("No clarification rounds were needed for this request.")

    assumptions = run_notes.get("assumptions", [])

    st.markdown("**Search assumptions**")

    if assumptions:
        for assumption in assumptions:
            st.markdown(f"- {assumption}")

    else:
        st.write("No assumptions were recorded.")

    st.markdown("**Search plan and execution**")

    plan_rows = [
        ("Raw postings received", run_notes.get("raw_postings_received")),
        ("Unique postings retained", run_notes.get("retained_postings")),
        ("Relevant postings", run_notes.get("relevant_postings")),
        ("Occupational postings", run_notes.get("occupational_postings")),
        ("Completed assessments", run_notes.get("completed_assessments")),
        ("Failed assessments", run_notes.get("failed_assessments")),
        ("Pending assessments", run_notes.get("pending_assessments")),
        ("Broadening attempts", run_notes.get("broadening_attempts")),
        ("Lookback window (days)", run_notes.get("lookback_days")),
        (
            "Coverage assessment",
            _coverage_label(run_notes.get("coverage"))
            if run_notes.get("coverage")
            else None,
        ),
    ]

    for label, value in plan_rows:
        st.markdown(
            f"- **{label}:** " + (str(value) if value is not None else "Not recorded")
        )

    warnings = run_notes.get("warnings", [])

    if warnings:
        st.markdown("**Run warnings (coverage and provider limitations)**")

        for warning in warnings:
            st.warning(warning)

    if vm.limitations:
        st.markdown("**Report limitations**")

        for limitation in vm.limitations:
            st.markdown(f"- {limitation}")

    with st.expander("Raw run notes payload", expanded=False):
        st.code(_json_block(run_notes), language="json")
