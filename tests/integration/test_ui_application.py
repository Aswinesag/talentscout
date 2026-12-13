"""Streamlit AppTest integration for the research workspace.

Covers startup without provider calls, complete/limited/failed
rendering, artifact replay distinctness and rerun safety. The
real production graph is never executed here: reports are seeded
from the validated backend fixture and replay uses existing
verified local artifacts.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from talent_scout.ui import navigation
from talent_scout.ui import session as session_module
from talent_scout.ui.adapters import adapt_terminal_state
from talent_scout.ui.controller import WorkspaceController

APP_PATH = Path(__file__).resolve().parents[2] / "app.py"

LONDON_THREAD = "e3dbd28b-036c-4e41-95ed-9d1ed64ffc99"


def run_app(session=None, controller=None, page="New research", timeout=30):
    at = AppTest.from_file(APP_PATH, default_timeout=timeout)

    if session is not None:
        at.session_state[session_module.SESSION_KEY] = session

    if controller is not None:
        at.session_state["talentscout_controller"] = controller

    at.run()

    # Select the requested page through the pills widget API.
    # (Pre-seeding session_state does not stick for pills; the
    # widget API is the supported interaction path.)
    if page != navigation.DEFAULT_PAGE:
        group = navigation.group_of(page)

        target_key = navigation.group_key(group) if group else None

        for pills_widget in at.pills:
            if pills_widget.key == target_key:
                pills_widget.set_value(page)

                at.run()

                break

    return at


def seeded_session(make_ui_report, execution_status="complete"):
    session = session_module.UISession()

    session.raw_request = "Backend Developer in Austin, Texas"

    state = make_ui_report()

    session.result = adapt_terminal_state(state)

    session.execution_status = execution_status

    session.execution = "finished"

    session.stage = "Complete"

    return session


def test_startup_without_provider_calls(make_ui_report):
    at = run_app()

    at.run()

    assert not at.exception

    controller = at.session_state["talentscout_controller"]

    assert controller.worker is None

    session = at.session_state[session_module.SESSION_KEY]

    assert session.execution == "idle"

    # The landing screen renders without starting any research.
    joined = " ".join(
        block.value for block in at.markdown if isinstance(block.value, str)
    )

    assert "TALENTSCOUT" in joined


def test_complete_execution_rendering(make_ui_report):
    session = seeded_session(make_ui_report, "complete")

    at = run_app(session=session, page="Research overview")

    assert not at.exception

    rendered = _all_text(at)

    assert "EXECUTION COMPLETE" in rendered

    assert "BRIEF VERIFIED" in rendered

    assert "Backend Developer" in rendered

    assert "Hiring outlook" in rendered


def test_limited_execution_rendering(make_ui_report):
    session = seeded_session(make_ui_report, "limited")

    at = run_app(session=session, page="Research overview")

    assert not at.exception

    rendered = _all_text(at)

    # A verified brief with limited execution must show both.
    assert "BRIEF VERIFIED" in rendered

    assert "EXECUTION LIMITED" in rendered


def test_unknown_execution_not_assumed_complete():
    if not (Path("artifacts/briefs") / LONDON_THREAD).is_dir():
        pytest.skip("London artifact not present in this checkout.")

    controller = WorkspaceController(
        graph_factory=lambda: None,
        artifact_root=Path("artifacts"),
    )

    session = session_module.UISession()

    controller.load_replay(session, LONDON_THREAD)

    at = run_app(
        session=session,
        controller=controller,
        page="Research overview",
    )

    assert not at.exception

    rendered = _all_text(at)

    assert "ARTIFACT INSPECTION MODE" in rendered

    # Justified assertion change (Phase 6.3 Task A): historical
    # artifacts without execution-status metadata must be
    # explicitly identified as historical research with the
    # uncertainty preserved, not presented with an ambiguous
    # "UNKNOWN" status.
    assert "HISTORICAL RESEARCH" in rendered

    assert "STATUS NOT RECORDED" in rendered


def test_failed_execution_rendering(make_ui_report):
    session = session_module.UISession()

    session.execution = "finished"

    session.failure = "generate_hiring_brief: EvidenceVerificationError."

    at = run_app(session=session, page="New research")

    assert not at.exception

    rendered = _all_text(at)

    # Justified assertion change (Phase 6.3 Task H/F): the raw
    # technical failure string is no longer the primary message;
    # a human-readable explanation leads and the sanitized
    # diagnostic moves to a secondary expander.
    assert "could not verify the final report" in rendered

    assert "Previous run failed:" not in rendered


def test_report_downloads_available(make_ui_report):
    session = seeded_session(make_ui_report, "complete")

    at = run_app(session=session, page="Research overview")

    assert not at.exception

    labels = [button.label for button in at.download_button]

    assert "hiring_brief.json" in labels

    assert "hiring_brief.md" in labels

    assert "evidence_catalog.json" in labels


def test_reruns_do_not_start_research_or_duplicate_state(make_ui_report):
    session = session_module.UISession()

    at = run_app(session=session, page="New research")

    assert not at.exception

    controller_after_first = at.session_state["talentscout_controller"]

    at.run()

    assert not at.exception

    controller_after_second = at.session_state["talentscout_controller"]

    assert controller_after_second is controller_after_first

    assert controller_after_second.worker is None

    session_after = at.session_state[session_module.SESSION_KEY]

    assert session_after.execution == "idle"


def _all_text(at) -> str:
    chunks = []

    for attribute in (
        "markdown",
        "header",
        "subheader",
        "title",
        "caption",
        "info",
        "warning",
        "error",
    ):
        for block in getattr(at, attribute):
            value = getattr(block, "value", "")

            if isinstance(value, str):
                chunks.append(value)

    for metric in at.metric:
        chunks.append(f"{metric.label} {metric.value}")

    return " ".join(chunks)


def test_sidebar_status_consistent_with_visible_report(make_ui_report):
    """Regression: the sidebar must never say NO REPORT LOADED
    while a verified report is visible in the main workspace."""

    session = seeded_session(make_ui_report, "complete")

    at = run_app(session=session, page="Research overview")

    assert not at.exception

    sidebar_text = " ".join(
        block.value for block in at.sidebar.markdown if isinstance(block.value, str)
    )

    assert "EXECUTION COMPLETE" in sidebar_text

    assert "BRIEF VERIFIED" in sidebar_text

    assert "NO REPORT LOADED" not in sidebar_text

    # The sidebar shows the actual active research title.
    captions = " ".join(
        block.value for block in at.sidebar.caption if isinstance(block.value, str)
    )

    assert "Backend Developer in Austin, Texas" in captions


def test_fresh_execution_never_presents_unknown(make_ui_report):
    """Regression: a fresh live execution must never show UNKNOWN."""

    session = seeded_session(make_ui_report, "limited")

    at = run_app(session=session, page="Research overview")

    assert not at.exception

    rendered = _all_text(at)

    assert "EXECUTION LIMITED" in rendered

    assert "UNKNOWN" not in rendered


def test_incomplete_assessments_prominently_explained(make_ui_report):
    """Regression: incomplete assessment coverage (17 of 20) must
    carry a prominent plain-language limitation, never a
    comprehensive presentation. The counts stay consistent with
    the 6 confirmed matches and 20 retained postings."""

    session = seeded_session(make_ui_report, "limited")

    run_notes = session.result["hiring_brief"]["run_notes"]

    run_notes["completed_assessments"] = 17

    run_notes["pending_assessments"] = 3

    at = run_app(session=session, page="Research overview")

    assert not at.exception

    warnings = " ".join(
        block.value for block in at.warning if isinstance(block.value, str)
    )

    assert "We completed 17 of the 20 job posting assessments" in warnings

    assert "additional research is needed" in warnings


def test_readability_of_report_metadata(make_ui_report):
    """Regression: country codes and ISO timestamps are presented
    in readable form on the overview."""

    session = seeded_session(make_ui_report, "complete")

    at = run_app(session=session, page="Research overview")

    assert not at.exception

    rendered = _all_text(at)

    assert "United States" in rendered

    # The raw ISO timestamp must not be presented as-is.
    assert "T00:00:00" not in rendered and "+00:00" not in rendered


def test_navigation_pages_are_grouped_and_supported(make_ui_report):
    """Regression: navigation uses the grouped pills model with
    the Phase 6.3 page names."""

    session = seeded_session(make_ui_report, "complete")

    at = run_app(session=session, page="Hiring demand")

    assert not at.exception

    rendered = _all_text(at)

    assert "Leading employers" in rendered or "Employer" in rendered

    at = run_app(session=session, page="Research notes")

    assert not at.exception

    rendered = _all_text(at)

    assert "Original hiring request" in rendered


# ----------------------------------------------------------------------
# Live terminal-state synchronization (AppTest, provider-boundary
# doubles only; the real graph is never executed here)
# ----------------------------------------------------------------------


class StubTerminalGraph:
    """Deterministic graph double streaming real-shaped node updates.

    The final update mirrors the production reporting node payload
    (verified brief, evidence catalog, execution status), so the
    worker, controller and adapters run their real code paths.
    """

    def __init__(self, payload, error=None):
        self._payload = payload
        self._error = error
        self.stream_calls = 0

    def stream(self, graph_input, config, stream_mode=None):
        self.stream_calls += 1

        if self._error is not None:
            raise self._error

        yield {"assess": {"raw_request": "Backend Developer in Austin, Texas"}}

        yield {"generate_hiring_brief": self._payload}


def _live_workspace(
    make_ui_report, tmp_path, *, execution_status="limited", error=None
):
    """Fresh AppTest session with a stub-backed controller."""

    payload = make_ui_report(execution_status=execution_status)

    if execution_status == "limited":
        run_notes = payload["hiring_brief"]["run_notes"]

        # 17 of 20 assessments completed, 3 pending: the counts
        # must reconcile with the retained-posting total and keep
        # the 6 confirmed matches within completed assessments,
        # exactly as the production schema requires.
        run_notes["completed_assessments"] = 17
        run_notes["pending_assessments"] = 3

    graph = StubTerminalGraph(payload, error=error)

    factories = []

    def graph_factory():
        factories.append(graph)

        return graph

    controller = WorkspaceController(
        graph_factory=graph_factory,
        artifact_root=tmp_path,
    )

    at = AppTest.from_file(APP_PATH, default_timeout=30)

    at.session_state["talentscout_controller"] = controller

    at.run()

    return at, controller, graph, factories


def _submit_request(at, request="Backend Developer in Austin, Texas"):
    text_area = at.text_area[0]

    text_area.set_value(request)

    submit = next(
        button for button in at.button if "Start research" in (button.label or "")
    )

    submit.set_value(True)

    at.run()


def _wait_for(at, predicate, timeout=10.0):
    import time as _time

    deadline = _time.monotonic() + timeout

    while _time.monotonic() < deadline:
        at.run()

        if predicate():
            return True

        _time.sleep(0.05)

    return False


def test_suggestion_populates_input_without_provider_calls():
    at = run_app()

    assert not at.exception

    session = at.session_state[session_module.SESSION_KEY]

    assert session.execution == "idle"

    assert at.session_state["talentscout_controller"].worker is None

    suggestion = next(
        button for button in at.button if button.label == "Backend Developer in London"
    )

    suggestion.set_value(True)

    at.run()

    assert not at.exception

    assert at.text_area[0].value == "Backend Developer in London"

    session = at.session_state[session_module.SESSION_KEY]

    # Populating the input never starts provider work.
    assert session.execution == "idle"

    assert at.session_state["talentscout_controller"].worker is None


def test_explicit_submission_starts_exactly_one_execution(make_ui_report, tmp_path):
    at, controller, graph, factories = _live_workspace(make_ui_report, tmp_path)

    _submit_request(at)

    assert not at.exception

    assert len(factories) == 1

    session = at.session_state[session_module.SESSION_KEY]

    assert _wait_for(at, lambda: session.execution == "finished")

    assert graph.stream_calls == 1

    assert len(factories) == 1

    assert session.execution_status == "limited"

    assert session.result is not None


def test_terminal_limited_execution_propagates_to_report_and_sidebar(
    make_ui_report,
    tmp_path,
):
    at, controller, graph, factories = _live_workspace(make_ui_report, tmp_path)

    _submit_request(at)

    session = at.session_state[session_module.SESSION_KEY]

    assert _wait_for(at, lambda: session.execution == "finished")

    # Verified report and limited execution coexist.
    assert session.result["brief_status"] == "verified"

    assert session.execution_status == "limited"

    at = run_app(session=session, controller=controller, page="Research overview")

    assert not at.exception

    sidebar_text = " ".join(
        block.value for block in at.sidebar.markdown if isinstance(block.value, str)
    )

    assert "EXECUTION LIMITED" in sidebar_text

    assert "BRIEF VERIFIED" in sidebar_text

    assert "NO REPORT LOADED" not in sidebar_text

    rendered = _all_text(at)

    assert "BRIEF VERIFIED" in rendered

    assert "EXECUTION LIMITED" in rendered

    # Primary user-facing message for a limited run.
    assert "Research completed with some limitations" in rendered

    # Coverage explanation generated from actual validated values:
    # 17 of 20 assessments completed, 6 confirmed matches in the
    # fixture (consistent: 6 <= 17 <= 20).
    assert "We completed 17 of the 20 job posting assessments" in rendered

    assert "identified 6 job postings that matched your hiring requirements" in (
        rendered
    )

    assert "Assessment coverage 17 of 20 (85%)" in rendered


def test_terminal_state_survives_subsequent_reruns(make_ui_report, tmp_path):
    at, controller, graph, factories = _live_workspace(make_ui_report, tmp_path)

    _submit_request(at)

    session = at.session_state[session_module.SESSION_KEY]

    assert _wait_for(at, lambda: session.execution == "finished")

    result_first = session.result

    artifact_first = session.artifact_dir

    for _ in range(3):
        at.run()

        assert not at.exception

    session = at.session_state[session_module.SESSION_KEY]

    assert session.execution == "finished"

    assert session.execution_status == "limited"

    assert session.result is result_first

    assert session.artifact_dir == artifact_first

    # No rerun started another execution or rebuilt the graph.
    assert graph.stream_calls == 1

    assert len(factories) == 1


def test_complete_execution_retains_complete_status(make_ui_report, tmp_path):
    at, controller, graph, factories = _live_workspace(
        make_ui_report,
        tmp_path,
        execution_status="complete",
    )

    _submit_request(at)

    session = at.session_state[session_module.SESSION_KEY]

    assert _wait_for(at, lambda: session.execution == "finished")

    assert session.execution_status == "complete"

    at = run_app(session=session, controller=controller, page="Research overview")

    sidebar_text = " ".join(
        block.value for block in at.sidebar.markdown if isinstance(block.value, str)
    )

    assert "EXECUTION COMPLETE" in sidebar_text

    assert "BRIEF VERIFIED" in sidebar_text


def test_failed_execution_maps_to_failed_status_not_unknown(
    make_ui_report,
    tmp_path,
):
    at, controller, graph, factories = _live_workspace(
        make_ui_report,
        tmp_path,
        error=RuntimeError("provider unavailable"),
    )

    _submit_request(at)

    session = at.session_state[session_module.SESSION_KEY]

    assert _wait_for(at, lambda: session.execution == "finished")

    # A live failed execution is never UNKNOWN.
    assert session.execution_status == "failed"

    assert session.result is None

    at = run_app(session=session, controller=controller, page="New research")

    rendered = _all_text(at)

    assert not at.exception

    # Human-readable message first; the raw exception type stays
    # out of the primary experience (the sanitized diagnostic is
    # inside a secondary expander).
    assert "the run ended before a verified report could be produced" in rendered

    assert "Please try again or adjust your hiring requirements" in rendered

    assert "RuntimeError" not in rendered.split("preserved.")[0]
