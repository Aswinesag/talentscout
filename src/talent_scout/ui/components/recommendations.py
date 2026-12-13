"""Recommendations as action-oriented guidance with evidence.

Each recommendation presents the recommended action, the reason,
supporting evidence, and confidence with limitations. Internal
category labels are replaced with meaningful headings; no
recommendations are fabricated and weak observations are never
presented as mandatory requirements.
"""

from __future__ import annotations

import streamlit as st

from talent_scout.ui import presentation
from talent_scout.ui.view_models import ReportViewModel, recommendation_rows


def render_recommendations(vm: ReportViewModel) -> None:
    st.subheader("Hiring recommendations")

    rows = recommendation_rows(vm)

    if not rows:
        st.info("The verified brief does not contain recommendations for this run.")

        return

    st.caption(
        "Each recommendation is grounded in the verified evidence "
        "referenced below. Recommendations with limited supporting "
        "evidence should be validated with your hiring team."
    )

    for row in rows:
        heading = presentation.recommendation_heading(row["type"])

        with st.container(border=True):
            st.markdown(f"**{heading}**")

            if row["recommendation"]:
                st.write(row["recommendation"])

            if row["rationale"]:
                st.markdown(f"**Why:** {row['rationale']}")

            supporting = row["supporting_posting_count"]

            if isinstance(supporting, int):
                evidence_note = (
                    f"Supporting evidence: "
                    f"{presentation.number_word(supporting)} posting"
                    f"{'' if supporting == 1 else 's'}"
                )

            else:
                evidence_note = "Supporting evidence: not recorded"

            st.caption(f"{evidence_note} \u00b7 Confidence: {row['confidence']}")

            # Unsupported or low-confidence recommendations are
            # precautionary guidance, never market-backed
            # conclusions and never mandatory requirements.
            if supporting == 0 or row["confidence"] == "Low":
                st.caption(
                    "Precautionary guidance \u2014 this recommendation "
                    "is not supported by confirmed posting evidence "
                    "and should be validated with your hiring team."
                )

            if row["evidence_ids"]:
                references = ", ".join(
                    f"`{evidence_id}`" for evidence_id in row["evidence_ids"]
                )

                st.markdown(f"**Evidence references:** {references}")

            for limitation in row["limitations"]:
                st.caption(
                    "Limitation: " + presentation.naturalize_statement(limitation)
                )
