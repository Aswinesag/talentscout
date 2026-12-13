"""Failed-report persistence and offline reproduction (Phase 6.4, Task 7).

When final brief generation fails, the validated research inputs
needed to reproduce reporting must be available on disk through
the existing artifact persistence mechanism, without exporting an
unverified brief as verified and without restarting any provider
request.
"""

import json
import subprocess
import sys
from pathlib import Path

from test_outlook_degradation import make_degraded_intelligence
from test_ui_failure_reporting import failed_state_fixture
from test_zero_match_reporting import THREAD_ID, build_state

from talent_scout.ui import session as session_module
from talent_scout.ui.controller import WorkspaceController
from talent_scout.ui.events import EVENT_FAILED, EventQueue
from talent_scout.ui.worker import ResearchWorker

ROOT = Path(__file__).resolve().parents[2]


def make_controller(result, artifact_root):
    controller = WorkspaceController(
        graph_factory=lambda: None,
        artifact_root=artifact_root,
    )

    controller.events = EventQueue()

    worker = ResearchWorker(
        graph_factory=lambda: None,
        request="Data Analyst in Bangalore",
        thread_id=THREAD_ID,
        events=controller.events,
    )

    worker.result = result

    controller.worker = worker

    return controller


def test_failed_run_persists_reporting_inputs(tmp_path):
    controller = make_controller(failed_state_fixture(), tmp_path)

    session = session_module.UISession()

    session.thread_id = THREAD_ID

    controller.events.emit(
        EVENT_FAILED,
        message="generate_hiring_brief: EvidenceVerificationError.",
        stage="Failed",
        failed_stage="Synthesizing brief",
        errors=["generate_hiring_brief: EvidenceVerificationError."],
    )

    controller.consume_events(session)

    failed_dir = tmp_path / "failed_runs" / THREAD_ID

    inputs_path = failed_dir / "reporting_inputs.json"

    assert inputs_path.exists()

    manifest = json.loads((failed_dir / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["thread_id"] == THREAD_ID
    assert manifest["status"] == "reporting_failed"
    assert "EvidenceVerificationError" in manifest["failure"]

    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))

    # The saved payload is the validated research state: no
    # unverified brief is exported as verified.
    assert inputs.get("brief_status") is None

    assert inputs.get("hiring_brief") is None

    # The original thread ID is preserved in the session.
    assert session.thread_id == THREAD_ID


def test_reproduction_script_succeeds_on_persisted_inputs(
    tmp_path,
    make_analytics_posting,
    analytics_reference_time,
):
    intelligence, occupational, skills = make_degraded_intelligence(
        make_analytics_posting,
        analytics_reference_time,
    )

    state = build_state(
        intelligence,
        occupational=occupational,
        skills=skills,
    )

    controller = make_controller(state, tmp_path)

    session = session_module.UISession()

    session.thread_id = THREAD_ID

    controller.events.emit(
        EVENT_FAILED,
        message="Simulated reporting failure.",
        stage="Failed",
    )

    controller.consume_events(session)

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "reproduce_failed_report.py"),
            THREAD_ID,
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr

    assert "Reporting succeeded" in result.stdout

    assert "brief_status=verified" in result.stdout


def test_reproduction_script_reports_missing_inputs(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "reproduce_failed_report.py"),
            "00000000-0000-0000-0000-000000000000",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 1

    assert "No reproducible reporting inputs" in result.stdout


def test_reproduction_script_falls_back_to_preserved_exports(
    tmp_path,
    make_analytics_posting,
    analytics_reference_time,
):
    """An incomplete mid-flight payload falls back to the graph's
    preserved per-thread retrieval and analytics exports."""

    import json as json_module

    intelligence, occupational, skills = make_degraded_intelligence(
        make_analytics_posting,
        analytics_reference_time,
    )

    state = build_state(
        intelligence,
        occupational=occupational,
        skills=skills,
    )

    # Persist an incomplete mid-flight snapshot (the shape older
    # failures were saved with).
    failed_dir = tmp_path / "failed_runs" / THREAD_ID

    failed_dir.mkdir(parents=True)

    (failed_dir / "reporting_inputs.json").write_text(
        json_module.dumps(
            {
                "status": "failed",
                "errors": ["generate_hiring_brief: EvidenceVerificationError."],
                "raw_request": "Data Analyst in Bangalore",
                "market_intelligence": state["market_intelligence"],
                "retrieval_statistics": {
                    "relevant_postings": 0,
                    "completed_assessments": 20,
                    "unique_postings": 20,
                },
            }
        ),
        encoding="utf-8",
    )

    # Persist the graph's complete per-thread exports.
    retrieval_dir = tmp_path / "retrieval" / THREAD_ID

    retrieval_dir.mkdir(parents=True)

    analytics_dir = tmp_path / "analytics" / THREAD_ID

    analytics_dir.mkdir(parents=True)

    export_map = {
        (retrieval_dir, "run_notes.json"): {
            "request": "Data Analyst in Bangalore",
            "warnings": [],
            "assumptions": [],
            "clarifications": [],
        },
        (retrieval_dir, "raw_postings.json"): state["raw_postings"],
        (retrieval_dir, "relevant_postings.json"): state["relevant_postings"],
        (retrieval_dir, "occupational_postings.json"): state["occupational_postings"],
        (retrieval_dir, "relevance_decisions.json"): state["relevance_decisions"],
        (retrieval_dir, "search_plan.json"): state["search_plan"],
        (retrieval_dir, "search_attempts.json"): state["search_attempts"],
        (retrieval_dir, "retrieval_statistics.json"): state["retrieval_statistics"],
        (analytics_dir, "market_intelligence.json"): state["market_intelligence"],
        (analytics_dir, "skill_assessments.json"): state["skill_assessments"],
        (analytics_dir, "skill_inference_statistics.json"): {},
    }

    for (directory, name), payload in export_map.items():
        (directory / name).write_text(
            json_module.dumps(payload),
            encoding="utf-8",
        )

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "reproduce_failed_report.py"),
            THREAD_ID,
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr

    assert "falling back to the preserved" in result.stdout

    assert "Reporting succeeded" in result.stdout

    assert "brief_status=verified" in result.stdout


def test_reproduction_script_rejects_incomplete_payload_without_exports(
    tmp_path,
):
    """An incomplete payload with no preserved exports fails clearly."""

    import json as json_module

    failed_dir = tmp_path / "failed_runs" / THREAD_ID

    failed_dir.mkdir(parents=True)

    (failed_dir / "reporting_inputs.json").write_text(
        json_module.dumps(
            {
                "status": "failed",
                "retrieval_statistics": {
                    "relevant_postings": 0,
                    "completed_assessments": 20,
                },
            }
        ),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "reproduce_failed_report.py"),
            THREAD_ID,
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 1

    assert "falling back to the preserved" in result.stdout

    assert "No reproducible reporting inputs" in result.stdout


def test_persistence_failure_does_not_crash_the_session(tmp_path):
    controller = make_controller(failed_state_fixture(), tmp_path)

    session = session_module.UISession()

    session.thread_id = THREAD_ID

    # Make the persistence target unwritable without breaking the
    # terminal failure handling.
    (tmp_path / "failed_runs").write_text("not a directory")

    controller.events.emit(
        EVENT_FAILED,
        message="generate_hiring_brief: EvidenceVerificationError.",
        stage="Failed",
    )

    controller.consume_events(session)

    assert session.execution_status == "failed"

    assert session.partial_research is not None


def test_worker_thread_id_used_when_session_not_assigned(tmp_path):
    controller = make_controller(failed_state_fixture(), tmp_path)

    session = session_module.UISession()

    # The session was never assigned its thread ID (early failure);
    # the worker's canonical thread ID must still be preserved.
    controller.events.emit(
        EVENT_FAILED,
        message="generate_hiring_brief: EvidenceVerificationError.",
        stage="Failed",
    )

    controller.consume_events(session)

    manifest = json.loads(
        (tmp_path / "failed_runs" / THREAD_ID / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    assert manifest["thread_id"] == THREAD_ID
