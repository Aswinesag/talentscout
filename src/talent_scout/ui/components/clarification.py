"""Native clarification rendering.

The questions shown here come from the real LangGraph interrupt
payload; answers resume the same graph execution on the original
thread ID through the controller. No UI-side question synthesis.
"""

from __future__ import annotations

import streamlit as st

from talent_scout.ui import session as session_module
from talent_scout.ui.controller import WorkspaceController

ANSWER_KEY_PREFIX = "ts_clarification_answer_"


def render_clarification(
    session: session_module.UISession,
    controller: WorkspaceController,
) -> None:
    if session.execution != "awaiting_clarification":
        return

    st.info(
        f"The research assistant needs clarification "
        f"(round {session.clarification_round} of the request). "
        "Answer below to resume the same research run."
    )

    questions = session.pending_questions

    with st.form("ts_clarification_form", border=True):
        answers: list[str] = []

        for index, question in enumerate(questions):
            answer = st.text_input(
                f"{index + 1}. {question}",
                key=f"{ANSWER_KEY_PREFIX}{session.clarification_round}_{index}",
            )

            answers.append(answer or "")

        resume = st.form_submit_button("Resume research", type="primary")

    if not resume:
        return

    missing = [i + 1 for i, answer in enumerate(answers) if not answer.strip()]

    if missing:
        st.warning("Answer every question to resume: " + ", ".join(map(str, missing)))

        return

    controller.resume_clarification(session, answers)

    st.rerun()
