"""TalentScout interactive research workspace.

Entry point for the Streamlit application. The app owns no
analytics: every report value comes from the validated backend
report, execution runs the real production graph in a session
background worker, and clarification uses native LangGraph
interrupts resumed on the original thread ID.
"""

from __future__ import annotations

import streamlit as st

from talent_scout.config import Settings
from talent_scout.ui import navigation
from talent_scout.ui import session as session_module
from talent_scout.ui.components import (
    clarification,
    compensation,
    demand,
    downloads,
    evidence,
    execution,
    intake,
    overview,
    partial,
    recommendations,
    run_notes,
    skills,
)
from talent_scout.ui.controller import WorkspaceController, default_graph_factory
from talent_scout.ui.presentation import sidebar_status
from talent_scout.ui.theme import base_css

CONTROLLER_KEY = "talentscout_controller"

ACTIVE_EXECUTIONS = {"running", "awaiting_clarification"}

_PAGE_ROUTES = {
    "Research overview": "overview",
    "Hiring demand": "demand",
    "Compensation": "compensation",
    "Skills": "skills",
    "Recommendations": "recommendations",
    "Supporting evidence": "evidence",
    "Research notes": "run_notes",
}


def get_controller() -> WorkspaceController:
    controller = st.session_state.get(CONTROLLER_KEY)

    if controller is None:
        controller = WorkspaceController(graph_factory=default_graph_factory)

        st.session_state[CONTROLLER_KEY] = controller

    return controller


@st.fragment(run_every="2s")
def live_panel(session, controller) -> None:
    was_active = session.execution in ACTIVE_EXECUTIONS

    controller.consume_events(session)

    execution.render_execution(session, controller)

    clarification.render_clarification(session, controller)

    if was_active and session.execution not in ACTIVE_EXECUTIONS:
        # A terminal event was consumed inside this fragment.
        # Refresh the whole application so the sidebar, report
        # and navigation never lag behind the worker.
        st.rerun(scope="app")


def _select_group(chosen_group: str):
    """Selection callback enforcing exclusive navigation groups."""

    def callback() -> None:
        navigation.clear_other_groups(st.session_state, chosen_group)

    return callback


def render_navigation() -> str:
    """Render the grouped sidebar navigation with pills controls."""

    for group, pages in navigation.GROUPS.items():
        st.markdown(
            f'<p class="ts-kicker">{navigation.GROUP_TITLES[group]}</p>',
            unsafe_allow_html=True,
        )

        st.pills(
            navigation.GROUP_TITLES[group],
            pages,
            selection_mode="single",
            key=navigation.group_key(group),
            label_visibility="collapsed",
            on_change=_select_group(group),
        )

    return navigation.resolve_page(st.session_state)


def _render_active_research_summary(session, controller) -> None:
    """Show the actual active research title and report status."""

    title = None

    if session.replay:
        title = f"Historical research: {session.replay_label}"

    elif session.raw_request:
        title = session.raw_request

    if title:
        st.caption(title)

    for pill in sidebar_status(session):
        st.markdown(pill, unsafe_allow_html=True)

    if session.execution == "finished" and st.button(
        "Start new research", key="ts_new_research"
    ):
        controller.worker = None
        controller.events = None

        session_module.reset_for_new_research(session)

        st.rerun()


def render_report_pages(page: str, session) -> None:
    result = session.result

    if not result:
        if session.partial_research:
            partial.render_partial_research(session.partial_research, page=page)

            return

        st.info(
            "No verified research report is available yet. Start a new "
            "research run or open an artifact in inspection mode."
        )

        return

    from talent_scout.ui.view_models import build_view_model

    vm = build_view_model(
        brief=result["hiring_brief"],
        catalog=result["evidence_catalog"],
        verification=result.get("brief_verification"),
        execution_status=session.execution_status,
        run_notes_source=result.get("run_notes_source"),
        sources={
            posting_id: record for posting_id, record in (session.sources or {}).items()
        },
        historical=bool(session.replay),
    )

    if session.export_error:
        st.warning(session.export_error)

    if session.replay:
        st.info(
            f"ARTIFACT INSPECTION MODE \u2014 offline replay of research "
            f"run `{session.replay_label}`. No provider calls are made "
            "in this mode."
        )

    route = _PAGE_ROUTES.get(page)

    if route == "overview":
        overview.render_overview(vm)

        downloads.render_downloads(session)

    elif route == "demand":
        demand.render_demand(vm)

    elif route == "compensation":
        compensation.render_compensation(vm)

    elif route == "skills":
        skills.render_skills(vm)

    elif route == "recommendations":
        recommendations.render_recommendations(vm)

    elif route == "evidence":
        evidence.render_evidence(vm)

    elif route == "run_notes":
        run_notes.render_run_notes(vm)


def render_sidebar(session, controller) -> str:
    with st.sidebar:
        st.markdown(
            '<p class="ts-kicker">TALENTSCOUT</p>',
            unsafe_allow_html=True,
        )

        page = render_navigation()

        st.divider()

        _render_active_research_summary(session, controller)

        st.divider()

        with st.expander("Artifact inspection", expanded=False):
            st.caption(
                "Open a previously verified research run from local "
                "artifacts. Offline only: no provider calls are made."
            )

            candidates = controller.replay_candidates()

            if not candidates:
                st.caption("No compatible verified artifacts were found.")

            else:
                selected = st.selectbox(
                    "Verified research run",
                    options=[thread_id for thread_id, _ in candidates],
                    format_func=lambda thread_id: next(
                        label for cid, label in candidates if cid == thread_id
                    ),
                    key="ts_replay_select",
                )

                if st.button("Open artifact", key="ts_replay_open"):
                    controller.load_replay(session, selected)

                    st.rerun()

            if session.replay and st.button(
                "Exit inspection mode",
                key="ts_replay_exit",
            ):
                session_module.reset_for_new_research(session)

                st.rerun()

    return page


def main() -> None:
    st.set_page_config(
        page_title="TalentScout Research Workspace",
        page_icon=None,
        layout="wide",
    )

    base_css()

    session = session_module.get_session(st.session_state)

    controller = get_controller()

    # Consume any pending worker events on every full rerun so
    # navigation never lags behind the background execution.
    controller.consume_events(session)

    page = render_sidebar(session, controller)

    if session.execution in ACTIVE_EXECUTIONS:
        if page not in navigation.ACTIVE_PAGES:
            st.info(
                "A research run is active. Open 'Execution progress' for live updates."
            )

        if page in navigation.ACTIVE_PAGES:
            live_panel(session, controller)

        return

    if page == "New research":
        intake.render_intake(session, controller, Settings())

    else:
        render_report_pages(page, session)


if __name__ == "__main__":
    main()
