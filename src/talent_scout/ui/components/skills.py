"""Skill intelligence: observed competencies vs screening guidance.

Frequencies are observed evidence, not mandatory requirements.
No fixed top-N list is invented; all verified competencies are
shown with posting counts, denominators and confidence.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from talent_scout.ui.view_models import ReportViewModel, competency_frequencies

_OBSERVED_NOTE = (
    "Frequencies describe observed mentions in successfully assessed "
    "postings. An observed competency is not automatically mandatory; "
    "requirement levels are model-assisted interpretations and "
    "unmentioned skills are not necessarily unnecessary."
)


def render_skills(vm: ReportViewModel) -> None:
    st.subheader("Skill intelligence")

    coverage = vm.skill_coverage

    rows = competency_frequencies(vm)

    if not rows:
        statement = coverage.get("unavailable_statement")

        st.info(
            statement
            or "No verified skill evidence is available for this run. "
            "Recommend hiring-manager validation of required "
            "competencies rather than relying on extracted skill data."
        )

        return

    completed = vm.run_notes.get("completed_assessments")

    if isinstance(completed, int):
        st.metric(
            "Completed skill assessments",
            str(coverage.get("assessed", completed)),
        )

    st.caption(
        f"{len(rows)} verified competencies observed across the assessed "
        "postings. This is not a fixed top list; every verified "
        "competency is shown."
    )

    st.caption(
        "Each row's 'Share of assessed postings' is the number of "
        "postings mentioning the competency divided by the "
        "denominator: the number of postings successfully assessed "
        "for skills in that cohort. Postings that were not assessed "
        "are excluded from both sides."
    )

    frame = pd.DataFrame(
        [
            {
                "Competency": row["competency"],
                "Postings": row["postings"],
                "Share of assessed postings": (
                    f"{row['percentage']:.1f}%"
                    if isinstance(row["percentage"], (int, float))
                    else "Not available"
                ),
                "Denominator": row["denominator"],
                "Confidence": row["confidence"],
                "Evidence ID": row["evidence_id"],
            }
            for row in rows
        ]
    )

    st.dataframe(
        frame,
        width="stretch",
        hide_index=True,
        key="ts_skills_table",
    )

    st.caption(
        "Observed competencies are distinct from recommended screening "
        "requirements: see the Recommendations section for screening "
        "guidance with its own evidence and limitations. " + _OBSERVED_NOTE
    )

    with st.expander("Per-competency limitations", expanded=False):
        for row in rows:
            if row["limitations"]:
                st.markdown(
                    f"**{row['competency']}**: " + "; ".join(row["limitations"])
                )
