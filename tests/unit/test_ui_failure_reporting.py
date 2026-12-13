"""UI failure-reporting regressions (Phase 6.2).

A live terminal failure must map to a failed execution status
with preserved partial research, a failed graph node must never
be reported as a completed stage, and user-facing failure text
must stay human-readable. UNKNOWN remains reserved for
historical artifacts only.
"""

from datetime import UTC, datetime

from talent_scout.analytics.aggregation import analyze_market
from talent_scout.analytics.intelligence import build_market_intelligence
from talent_scout.schemas.analytics import AnalyticsContext
from talent_scout.ui import session as session_module
from talent_scout.ui.adapters import (
    GENERIC_FAILURE_MESSAGE,
    adapt_partial_state,
    humanize_failure,
    zero_match_summary,
)
from talent_scout.ui.controller import WorkspaceController
from talent_scout.ui.events import (
    EVENT_FAILED,
    EVENT_STAGE,
    EventQueue,
)
from talent_scout.ui.worker import ResearchWorker

REFERENCE_TIME = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)


def empty_intelligence():
    context = AnalyticsContext.model_validate(
        {
            "role": "Data Analyst",
            "location": "Bangalore",
            "country_code": "in",
            "requested_currency": "USD",
            "lookback_days": 30,
            "reference_time": REFERENCE_TIME,
            "coverage": "empty",
            "retained_postings": 0,
            "completed_assessments": 0,
            "failed_assessments": 0,
            "pending_assessments": 0,
        }
    )

    market = analyze_market(
        exact_postings=[],
        occupational_postings=[],
        context=context,
    )

    return build_market_intelligence(
        market,
        assessments=[],
        minimum_postings=5,
        has_mandatory_constraints=True,
    )


# ----------------------------------------------------------------------
# Human-readable failure mapping
# ----------------------------------------------------------------------


def test_verification_failure_maps_to_human_message():
    message = humanize_failure(
        ["generate_hiring_brief: EvidenceVerificationError. Operation failed safely."]
    )

    assert "could not verify the final report" in message

    assert "EvidenceVerificationError" not in message

    assert "generate_hiring_brief" not in message


def test_unrecognized_failure_uses_generic_message():
    assert humanize_failure(["retrieval: TransportError."]) == GENERIC_FAILURE_MESSAGE

    assert humanize_failure([]) == GENERIC_FAILURE_MESSAGE

    assert humanize_failure(None) == GENERIC_FAILURE_MESSAGE


def test_zero_match_summary_reports_assessed_count():
    message = zero_match_summary(
        {
            "relevant_postings": 0,
            "completed_assessments": 20,
        }
    )

    assert "assessed 20 available job postings" in message

    assert "none could be confirmed" in message


def test_zero_match_summary_without_assessment_count():
    message = zero_match_summary({"relevant_postings": 0})

    assert "none could be confirmed" in message

    # Without an assessment count no specific number may be cited.
    assert not any(char.isdigit() for char in message)


def test_zero_match_summary_ignores_nonzero_and_invalid_statistics():
    assert zero_match_summary({"relevant_postings": 3}) is None

    # Invalid statistics never yield a fabricated count-bearing
    # message; the summary declines instead.
    assert zero_match_summary({"relevant_postings": "many"}) is None

    # Missing statistics fall back to the count-free baseline
    # message rather than inventing assessment numbers.
    message = zero_match_summary(None)

    assert "none could be confirmed" in message

    assert not any(char.isdigit() for char in message)


# ----------------------------------------------------------------------
# Partial-state preservation
# ----------------------------------------------------------------------


def failed_state_fixture():
    intelligence = empty_intelligence()

    return {
        "status": "failed",
        "errors": [
            "generate_hiring_brief: EvidenceVerificationError. Operation failed safely."
        ],
        "raw_request": "Data Analyst in Bangalore",
        "raw_postings": [
            {
                "posting_id": "adzuna:in:1",
                "title": "Junior Analyst",
                "company": "DataWorks",
            }
        ],
        "relevance_decisions": [
            {
                "posting_id": "adzuna:in:1",
                "verdict": "uncertain",
                "occupational_verdict": "match",
                "execution_status": "completed",
            }
        ],
        "skill_assessments": [
            {
                "posting_id": "adzuna:in:1",
                "execution_status": "completed",
                "skills": [{"canonical_name": "sql"}],
            }
        ],
        "market_intelligence": intelligence.model_dump(mode="json"),
        "retrieval_statistics": {
            "relevant_postings": 0,
            "completed_assessments": 20,
            "unique_postings": 20,
        },
        "search_plan": {"lookback_days": 30},
        "search_attempts": [{"attempt": 0, "status": "success"}],
        "retrieval_warnings": ["Search stopped: posting cap reached."],
        "assumptions": ["Interpreted 'analyst' as data analyst."],
        "clarification_history": [],
        "relevant_postings": [],
        "occupational_postings": ["adzuna:in:1"],
        "stage_timings": {"retrieval": 1.5},
    }


def test_adapt_partial_state_preserves_research_results():
    partial = adapt_partial_state(failed_state_fixture())

    assert partial["partial"] is True

    assert partial["brief_status"] is None

    assert partial["execution_status"] == "failed"

    assert partial["raw_request"] == "Data Analyst in Bangalore"

    assert partial["retrieval_statistics"]["completed_assessments"] == 20

    assert partial["search_plan"] == {"lookback_days": 30}

    assert partial["retrieval_warnings"] == ["Search stopped: posting cap reached."]

    assert partial["assumptions"] == ["Interpreted 'analyst' as data analyst."]

    # Relevance decisions keep posting identity from the raw
    # postings rather than dropping the records entirely.
    decision = partial["relevance_decisions"][0]

    assert decision["posting_id"] == "adzuna:in:1"

    assert decision["title"] == "Junior Analyst"

    assert decision["company"] == "DataWorks"

    assert partial["skill_assessments"] == [
        {
            "posting_id": "adzuna:in:1",
            "execution_status": "completed",
            "verified_skills": 1,
        }
    ]

    # Validated market analytics remain inspectable.
    assert partial["market_intelligence"] is not None


def test_adapt_partial_state_sanitizes_errors_and_invalid_intelligence():
    state = failed_state_fixture()

    state["errors"] = ["ok", 42, "generate_hiring_brief: ValueError."]

    state["market_intelligence"] = {"not": "a valid intelligence payload"}

    partial = adapt_partial_state(state)

    # Only string diagnostics survive; non-string entries are dropped.
    assert partial["errors"] == ["ok", "generate_hiring_brief: ValueError."]

    # Unusable analytics payloads are represented as unavailable,
    # never as zero-valued analytics.
    assert partial["market_intelligence"] is None


# ----------------------------------------------------------------------
# Worker stage lifecycle
# ----------------------------------------------------------------------


def make_worker():
    return ResearchWorker(
        graph_factory=lambda: None,
        request="Data Analyst in Bangalore",
        thread_id="9be9f7a3-8e69-45f3-8c57-fb8387475f7c",
        events=EventQueue(),
    )


def test_failing_node_marks_stage_failed_not_completed():
    worker = make_worker()

    interrupted = worker._consume(
        {
            "generate_hiring_brief": {
                "status": "failed",
                "errors": [
                    "generate_hiring_brief: EvidenceVerificationError. "
                    "Operation failed safely."
                ],
            }
        }
    )

    assert interrupted is None

    assert worker.stage_status["Synthesizing brief"] == "failed"


def test_zero_invocation_skill_extraction_is_skipped_not_completed():
    worker = make_worker()

    worker._consume(
        {
            "extract_skills": {
                "skill_inference_statistics": {
                    "logical_invocations": 0,
                    "requests_admitted": 0,
                },
                "skill_assessments": [],
            }
        }
    )

    assert worker.stage_status["Extracting skills"] == "skipped"

    worker._consume(
        {
            "extract_skills": {
                "skill_inference_statistics": {
                    "logical_invocations": 2,
                    "requests_admitted": 2,
                },
                "skill_assessments": [
                    {"posting_id": "adzuna:in:1", "execution_status": "completed"}
                ],
            }
        }
    )

    assert worker.stage_status["Extracting skills"] == "completed"


def test_terminal_failure_emits_failed_stage_and_errors():
    worker = make_worker()

    worker._consume(
        {
            "analyze_market": {
                "market_intelligence": empty_intelligence().model_dump(mode="json"),
            }
        }
    )

    worker._consume(
        {
            "generate_hiring_brief": {
                "status": "failed",
                "errors": ["generate_hiring_brief: ValueError."],
            }
        }
    )

    worker.state["status"] = "failed"

    worker._emit_terminal()

    assert worker.result is not None

    failed_events = [
        event for event in worker.events.drain() if event.kind == EVENT_FAILED
    ]

    assert len(failed_events) == 1

    payload = failed_events[0].payload

    assert payload["failed_stage"] == "Synthesizing brief"

    assert payload["errors"] == ["generate_hiring_brief: ValueError."]


# ----------------------------------------------------------------------
# Controller terminal failure handling
# ----------------------------------------------------------------------


def make_controller_with_result(result):
    controller = WorkspaceController(
        graph_factory=lambda: None,
    )

    controller.events = EventQueue()

    worker = ResearchWorker(
        graph_factory=lambda: None,
        request="Data Analyst in Bangalore",
        thread_id="9be9f7a3-8e69-45f3-8c57-fb8387475f7c",
        events=controller.events,
    )

    worker.result = result

    controller.worker = worker

    return controller


def test_controller_maps_live_failure_to_failed_status_with_partial_results():
    controller = make_controller_with_result(failed_state_fixture())

    session = session_module.UISession()

    controller.events.emit(
        EVENT_FAILED,
        message="generate_hiring_brief: EvidenceVerificationError.",
        stage="Failed",
        failed_stage="Synthesizing brief",
        errors=["generate_hiring_brief: EvidenceVerificationError."],
    )

    controller.consume_events(session)

    assert session.execution_status == "failed"

    assert session.stage == "Failed"

    assert session.partial_research is not None

    assert session.partial_research["partial"] is True

    assert session.partial_research["brief_status"] is None

    assert (
        session.partial_research["retrieval_statistics"]["completed_assessments"] == 20
    )


def test_controller_failure_without_worker_result_preserves_nothing():
    controller = make_controller_with_result(None)

    session = session_module.UISession()

    controller.events.emit(EVENT_FAILED, message="TransportError.", stage="Failed")

    controller.consume_events(session)

    assert session.execution_status == "failed"

    assert session.stage == "Failed"

    assert session.partial_research is None


def test_controller_cancelled_run_does_not_claim_failure():
    controller = make_controller_with_result(None)

    session = session_module.UISession()

    controller.events.emit(
        EVENT_FAILED,
        message="Execution cancelled after the current graph node completed.",
        stage="Failed",
        cancelled=True,
    )

    controller.consume_events(session)

    assert session.cancelled is True

    assert session.stage == "Cancelled"

    assert session.execution_status is None

    assert session.partial_research is None


def test_controller_stage_status_tracks_lifecycle_events():
    controller = make_controller_with_result(None)

    session = session_module.UISession()

    controller.events.emit(
        EVENT_STAGE,
        stage="Retrieving postings",
        node="retrieve_jobs",
        status="completed",
    )

    controller.events.emit(
        EVENT_STAGE,
        stage="Synthesizing brief",
        node="generate_hiring_brief",
        status="failed",
    )

    controller.consume_events(session)

    assert session.stage_status["Retrieving postings"] == "completed"

    assert session.stage_status["Synthesizing brief"] == "failed"

    # The failed stage must not appear among completed stages.
    assert "Retrieving postings" in session.completed_stages

    assert "Synthesizing brief" not in session.completed_stages
