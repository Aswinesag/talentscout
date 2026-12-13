"""Research landing screen: brand, intake form and process guidance.

Example suggestions populate the input only. Nothing in this
component initiates provider calls: research starts only when
the user activates the primary action and the controller
accepts the submission.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from talent_scout.ui import session as session_module
from talent_scout.ui.adapters import humanize_failure
from talent_scout.ui.controller import WorkspaceController
from talent_scout.ui.theme import base_css

REQUEST_INPUT_KEY = "ts_request_input"
START_KEY = "ts_start_research"

_EXAMPLES = [
    "Backend Developer in London",
    "Data Scientist in Bangalore with strong MLOps exposure",
    "Registered Nurse in Texas, evening shifts",
]

_PROCESS_STEPS = [
    "Clarify ambiguous parts of the request with you",
    "Plan and execute bounded job-posting retrieval",
    "Assess relevance, coverage and market demand",
    "Extract evidence-backed skill intelligence",
    "Synthesize and verify the hiring brief",
]


def _configure_display(settings: Any) -> dict[str, str]:
    return {
        "Search target": f"{settings.search_target_postings} postings",
        "Search window": f"Last {settings.search_lookback_days} days",
        "Relevance model calls": f"Up to {settings.relevance_max_model_calls}",
        "Skill model calls": f"Up to {settings.skill_max_model_calls}",
        "Clarification rounds": f"Up to {settings.max_clarification_rounds}",
    }


def render_intake(
    session: session_module.UISession,
    controller: WorkspaceController,
    settings: Any,
) -> None:
    base_css()

    st.markdown(
        '<p class="ts-kicker">TALENTSCOUT</p>',
        unsafe_allow_html=True,
    )

    st.title("Talent intelligence research workspace")

    st.write(
        "Describe the role you are hiring for. TalentScout retrieves real "
        "postings, verifies demand, compensation and skill evidence, and "
        "produces a verified hiring brief."
    )

    if session.failure:
        # Human-readable explanation first; the sanitized
        # diagnostic stays available in a secondary expander.
        st.error(humanize_failure([session.failure]))

        with st.expander("Technical detail (sanitized)", expanded=False):
            st.code(session.failure)

    for example in _EXAMPLES:
        if st.button(example, key=f"ts_example_{example}"):
            st.session_state[REQUEST_INPUT_KEY] = example
            st.rerun()

    with st.form(START_KEY, border=True):
        request = st.text_area(
            "Hiring request",
            key=REQUEST_INPUT_KEY,
            placeholder="e.g. Senior Backend Engineer in London, Python and AWS",
            height=100,
        )

        submitted = st.form_submit_button(
            "Start research",
            type="primary",
            width="stretch",
        )

    if submitted:
        if not request or not request.strip():
            st.warning("Enter a hiring request to start research.")
        elif not controller.start_research(session, request):
            st.warning(
                "A research run is already active. Wait for it to finish "
                "or start a new session."
            )
        else:
            st.rerun()

    st.divider()

    st.subheader("How the research runs")

    for index, step in enumerate(_PROCESS_STEPS, start=1):
        st.markdown(f"{index}. {step}")

    st.caption(
        "Runs use your configured provider quotas. Long runs stay "
        "available in the execution trace while inference proceeds."
    )

    st.subheader("Active configuration")

    for label, value in _configure_display(settings).items():
        st.markdown(f"**{label}:** {value}")
