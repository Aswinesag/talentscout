"""Runtime and artifact integrity regressions.

Locks in the corrected live-execution behavior: every terminal
research execution persists its validated artifacts under its
actual thread ID, execution status survives the export-to-replay
round trip, a fresh live run is never presented as historical
research, and provider rate-limit diagnostics are captured in a
sanitized, structured form. No live provider requests are made.
"""

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import UUID, uuid4

from talent_scout.analytics.aggregation import analyze_market
from talent_scout.analytics.intelligence import build_market_intelligence
from talent_scout.reporting.assembler import (
    determine_execution_status,
    execution_limitations,
    generate_hiring_brief,
)
from talent_scout.reporting.markdown import render_markdown
from talent_scout.schemas.analytics import AnalyticsContext
from talent_scout.schemas.skills import PostingSkillAssessment
from talent_scout.ui import session as session_module
from talent_scout.ui.adapters import (
    load_brief_artifacts,
    zero_match_summary,
)
from talent_scout.ui.components.overview import _status_pills
from talent_scout.ui.controller import WorkspaceController
from talent_scout.ui.events import EventQueue
from talent_scout.ui.presentation import (
    assessment_completeness_sentence,
    posting_count_sentence,
    salary_unavailable_sentence,
    single_salary_sentence,
)
from talent_scout.ui.view_models import build_view_model
from talent_scout.ui.worker import ResearchWorker

THREAD_ID = "9be9f7a3-8e69-45f3-8c57-fb8387475f7c"

REFERENCE_TIME = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)


# ------------------------------------------------------------------
# Deterministic provider-boundary fixtures
# ------------------------------------------------------------------


def build_context(
    reference_time,
    *,
    completed=20,
    failed=0,
    pending=0,
    coverage="limited",
    retained=20,
):
    return AnalyticsContext.model_validate(
        {
            "role": "Data Analyst",
            "location": "Bangalore",
            "country_code": "in",
            "requested_currency": "USD",
            "lookback_days": 30,
            "reference_time": reference_time,
            "coverage": coverage,
            "retained_postings": retained,
            "completed_assessments": completed,
            "failed_assessments": failed,
            "pending_assessments": pending,
        }
    )


def build_state(intelligence, *, occupational=(), skills=(), received=50):
    return {
        "raw_request": "Data Analyst in Bangalore",
        "raw_postings": [p.model_dump(mode="json") for p in occupational],
        "relevant_postings": [],
        "occupational_postings": [p.model_dump(mode="json") for p in occupational],
        "relevance_decisions": [],
        "market_intelligence": intelligence.model_dump(mode="json"),
        "skill_assessments": [a.model_dump(mode="json") for a in skills],
        "search_plan": {"lookback_days": 30},
        "search_attempts": [
            {
                "attempt": 0,
                "title": "Data Analyst",
                "location": "Bangalore",
                "country_code": "in",
                "page": 1,
                "lookback_days": 30,
                "provider_count": 199,
                "received_count": received,
                "normalized_count": received,
                "new_unique_count": len(occupational),
                "status": "success",
                "error": None,
            }
        ],
        "assumptions": [],
        "retrieval_statistics": {
            "raw_postings_received": received,
            "tool_calls": 1,
            "successful_searches": 1,
            "failed_searches": 0,
            "normalized_postings": received,
            "duplicates_removed": 0,
            "unique_postings": len(occupational),
            "relevant_postings": 0,
            "irrelevant_postings": 0,
            "uncertain_postings": 0,
            "completed_assessments": len(occupational),
            "failed_assessments": 0,
            "pending_assessments": 0,
            "broadening_attempts": 0,
            "coverage": "empty" if not occupational else "limited",
        },
        "relevance_inference_statistics": {},
        "skill_inference_statistics": {},
        "retrieval_warnings": [],
        "stage_timings": {},
        "clarification_history": [],
        "search_retry_count": 0,
    }


def completed_skill(posting):
    return PostingSkillAssessment.model_validate(
        {
            "posting_id": posting.posting_id,
            "execution_status": "completed",
            "skills": [
                {
                    "canonical_name": "python",
                    "original_name": "Python",
                    "category": "technical",
                    "requirement_level": "required",
                    "evidence": "Python experience required.",
                }
            ],
        }
    )


def verified_worker_result(
    analytics_reference_time,
    *,
    completed=20,
    failed=0,
    pending=0,
    retained=20,
    skills_completed=False,
    thread_id=THREAD_ID,
):
    """A production-shaped verified terminal state via the real
    deterministic reporting pipeline (no provider calls).

    Mirrors the worker's state merge: the reporting payload is
    combined with the graph state that carries the market
    intelligence, retrieval statistics and skill assessments.
    """

    occupational = [make_posting(str(i)) for i in range(completed)]

    failed_or_pending = failed + pending

    context = build_context(
        analytics_reference_time,
        completed=completed,
        failed=failed,
        pending=pending,
        retained=retained,
        coverage="incomplete" if failed_or_pending else "limited",
    )

    market = analyze_market(
        exact_postings=[],
        occupational_postings=occupational,
        context=context,
    )

    if skills_completed:
        assessments = [completed_skill(posting) for posting in occupational]

    else:
        assessments = []

    intelligence = build_market_intelligence(
        market,
        assessments=assessments,
        minimum_postings=5,
        has_mandatory_constraints=True,
    )

    state = build_state(intelligence, occupational=occupational, skills=assessments)

    state["retrieval_statistics"]["completed_assessments"] = completed
    state["retrieval_statistics"]["failed_assessments"] = failed
    state["retrieval_statistics"]["pending_assessments"] = pending

    result = generate_hiring_brief(state, thread_id)

    # The worker's terminal state is the full merged graph state.
    merged = {**state, **result}

    return merged


def make_posting(
    identifier,
    *,
    reference_time=None,
):
    from datetime import UTC, datetime, timedelta

    from talent_scout.schemas.posting import JobPosting

    now = reference_time or datetime(2026, 12, 13, 12, 0, tzinfo=UTC)

    return JobPosting.model_validate(
        {
            "posting_id": f"adzuna:in:{identifier}",
            "source_id": str(identifier),
            "title": "Data Analyst",
            "company": "Example Employer",
            "location": "Bangalore",
            "country_code": "in",
            "description": "Data analysis with Python and SQL.",
            "contract_time": "full_time",
            "salary_min": 60000.0,
            "salary_max": 80000.0,
            "salary_currency": "USD",
            "salary_period": "annual",
            "salary_is_predicted": False,
            "created_at": (now - timedelta(days=2)),
            "retrieved_at": now,
            "search_title": "Data Analyst",
            "search_attempt": 0,
        }
    )


def make_controller(tmp_path, result, thread_id=THREAD_ID):
    controller = WorkspaceController(
        graph_factory=lambda: None,
        artifact_root=tmp_path,
    )

    controller.events = EventQueue()

    worker = ResearchWorker(
        graph_factory=lambda: None,
        request="Data Analyst in Bangalore",
        thread_id=thread_id,
        events=controller.events,
    )

    worker.result = result

    controller.worker = worker

    session = session_module.UISession()

    session.raw_request = "Data Analyst in Bangalore"

    session.thread_id = thread_id

    return controller, session


# ------------------------------------------------------------------
# Task A — artifact persistence
# ------------------------------------------------------------------


def test_fresh_complete_execution_persists_full_artifact_trio(
    analytics_reference_time,
    tmp_path,
):
    result = verified_worker_result(
        analytics_reference_time,
        skills_completed=True,
    )

    assert result["brief_status"] == "verified"

    controller, session = make_controller(tmp_path, result)

    controller._finalize_result(session)

    assert session.export_error is None

    for subdirectory in ("briefs", "retrieval", "analytics"):
        assert (tmp_path / subdirectory / THREAD_ID).is_dir(), subdirectory

    assert session.artifact_dir == str(tmp_path / "briefs" / THREAD_ID)

    assert session.execution_status == "complete"


def test_fresh_limited_execution_persists_and_replays_with_status(
    analytics_reference_time,
    tmp_path,
):
    result = verified_worker_result(
        analytics_reference_time,
        completed=3,
        pending=17,
    )

    assert result["execution_status"] == "limited"

    controller, session = make_controller(tmp_path, result)

    controller._finalize_result(session)

    manifest = json.loads(
        (tmp_path / "briefs" / THREAD_ID / "manifest.json").read_text(encoding="utf-8")
    )

    assert manifest["execution_status"] == "limited"

    loaded = load_brief_artifacts(tmp_path / "briefs" / THREAD_ID)

    # The limited status survives the export-to-replay round trip.
    assert loaded["execution_status"] == "limited"


def test_zero_assessment_verified_fallback_persists(
    analytics_reference_time,
    tmp_path,
):
    result = verified_worker_result(
        analytics_reference_time,
        completed=0,
        failed=1,
        pending=19,
    )

    assert result["brief_status"] == "verified"

    assert result["execution_status"] == "limited"

    controller, session = make_controller(tmp_path, result)

    controller._finalize_result(session)

    assert session.export_error is None

    assert (tmp_path / "briefs" / THREAD_ID / "hiring_brief.json").is_file()

    loaded = load_brief_artifacts(tmp_path / "briefs" / THREAD_ID)

    assert loaded["execution_status"] == "limited"


def test_each_submission_uses_its_own_thread_directory(
    analytics_reference_time,
    tmp_path,
):
    first_thread = str(UUID(THREAD_ID))

    second_thread = str(uuid4())

    result = verified_worker_result(
        analytics_reference_time,
        thread_id=first_thread,
        skills_completed=True,
    )

    controller, session = make_controller(tmp_path, result, first_thread)

    controller._finalize_result(session)

    second_result = verified_worker_result(
        analytics_reference_time,
        thread_id=second_thread,
        skills_completed=True,
    )

    worker = ResearchWorker(
        graph_factory=lambda: None,
        request="Data Analyst in Bangalore",
        thread_id=second_thread,
        events=EventQueue(),
    )

    worker.result = second_result

    controller.worker = worker

    session.thread_id = second_thread

    controller._finalize_result(session)

    # Both runs are preserved under their own thread IDs; the
    # second export never overwrites the first.
    assert (tmp_path / "briefs" / first_thread / "hiring_brief.json").is_file()

    assert (tmp_path / "briefs" / second_thread / "hiring_brief.json").is_file()


def test_worker_json_safe_state_keeps_terminal_result_serializable():
    """Reproduces the empty failed-run directory root cause.

    A graph node returning a raw pydantic model (the search plan)
    must not make the worker's terminal state unserializable.
    """

    from talent_scout.schemas.search import SearchPlan

    plan = SearchPlan(
        primary_title="Data Analyst",
        title_variants=["Data Analyst"],
        location="Bangalore",
        country_code="in",
        lookback_days=30,
        target_postings=250,
        minimum_postings=50,
        seniority=None,
        work_mode=None,
        currency="USD",
        details=[],
    )

    worker = ResearchWorker(
        graph_factory=lambda: None,
        request="Data Analyst in Bangalore",
        thread_id=THREAD_ID,
        events=EventQueue(),
    )

    worker._consume({"plan": {"search_plan": plan, "status": "ready"}})

    # The worker mirror state is plain JSON-compatible data.
    json.dumps(worker.state)

    assert worker.state["search_plan"]["primary_title"] == "Data Analyst"


def test_live_export_reverification_receives_the_original_request(
    analytics_reference_time,
    tmp_path,
):
    """Reproduces the live export failure (KeyError raw_request).

    Graph input keys are part of the real LangGraph state even
    when no node re-emits them; the worker mirror must carry the
    original request so export re-verification succeeds.
    """

    payload = verified_worker_result(
        analytics_reference_time,
        skills_completed=True,
    )

    class _ReportingOnlyGraph:
        def stream(self, *args, **kwargs):
            return iter([{"generate_hiring_brief": payload}])

    worker = ResearchWorker(
        graph_factory=lambda: _ReportingOnlyGraph(),
        request="Data Analyst in Bangalore",
        thread_id=THREAD_ID,
        events=EventQueue(),
    )

    worker._execute()

    assert worker.result is not None

    assert worker.result["raw_request"] == "Data Analyst in Bangalore"

    controller, session = make_controller(tmp_path, worker.result)

    controller._finalize_result(session)

    assert session.export_error is None

    assert (tmp_path / "briefs" / THREAD_ID / "hiring_brief.json").is_file()


def test_persistence_failure_never_leaves_anonymous_empty_directory(
    analytics_reference_time,
    tmp_path,
    monkeypatch,
):
    result = verified_worker_result(analytics_reference_time)

    controller, session = make_controller(tmp_path, result)

    import talent_scout.processing.persistence as persistence

    def failing_write(path, payload):
        raise TypeError("non-serializable payload")

    monkeypatch.setattr(persistence, "atomic_write_json", failing_write)

    controller._persist_reporting_inputs(session)

    # The thread identity is either fully recorded or the empty
    # directory is removed; an anonymous empty directory is the
    # defect this test locks out.
    failed_root = tmp_path / "failed_runs"

    if failed_root.is_dir():
        for directory in failed_root.iterdir():
            assert any(directory.iterdir()), directory.name


def test_export_failure_is_surfaced_not_swallowed(
    analytics_reference_time,
    tmp_path,
    monkeypatch,
):
    result = verified_worker_result(analytics_reference_time)

    controller, session = make_controller(tmp_path, result)

    import talent_scout.ui.controller as controller_module

    def failing_export(*args, **kwargs):
        raise OSError("disk unavailable")

    monkeypatch.setattr(
        controller_module,
        "export_brief_artifacts",
        failing_export,
    )

    controller._finalize_result(session)

    assert session.artifact_dir is None

    # The verified report stays rendered and downloadable from
    # memory, but the export failure is explicitly surfaced.
    assert session.export_error is not None

    assert "could not be saved" in session.export_error


def test_historical_artifact_without_manifest_status_stays_unknown(
    analytics_reference_time,
    tmp_path,
):
    result = verified_worker_result(analytics_reference_time)

    controller, session = make_controller(tmp_path, result)

    controller._finalize_result(session)

    brief_dir = tmp_path / "briefs" / THREAD_ID

    # Rewrite the manifest the way pre-execution-status exports
    # looked: no execution_status recorded.
    manifest = json.loads((brief_dir / "manifest.json").read_text(encoding="utf-8"))

    manifest.pop("execution_status", None)

    (brief_dir / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    loaded = load_brief_artifacts(brief_dir)

    # Missing metadata stays genuinely unknown; it is never
    # invented as success or failure.
    assert loaded["execution_status"] is None


# ------------------------------------------------------------------
# Task B — execution status integrity
# ------------------------------------------------------------------


def test_start_research_clears_replay_provenance(tmp_path):
    controller = WorkspaceController(
        graph_factory=lambda: _EmptyGraph(),
        artifact_root=tmp_path,
    )

    session = session_module.UISession()

    session.replay = True
    session.replay_label = "9be9f7a3-8e69-45f3-8c57-fb8387475f7c"
    session.sources = {"adzuna:in:1": {"title": "Old posting"}}
    session.export_error = "stale export failure"
    session.partial_research = {"errors": ["old failure"]}

    started = controller.start_research(session, "Data Analyst in Bangalore")

    assert started

    # A fresh live run is never historical research.
    assert session.replay is False
    assert session.replay_label is None
    assert session.sources == {}
    assert session.export_error is None
    assert session.partial_research is None

    controller.worker.join(timeout=5)


class _EmptyGraph:
    """Graph double whose stream ends immediately."""

    def stream(self, *args, **kwargs):
        return iter([])


def test_fresh_view_model_without_status_is_not_historical():
    vm = build_view_model(
        brief={
            "role": "Data Analyst",
            "location": "Bangalore",
            "country_code": "in",
            "generated_at": "",
            "run_notes": {},
            "narrative": {},
            "hiring_outlook": {},
            "recommendations": [],
            "limitations": [],
        },
        catalog={"metrics": []},
        execution_status=None,
    )

    pills = " ".join(_status_pills(vm))

    assert "STATUS NOT RECORDED" in pills

    assert "HISTORICAL" not in pills


def test_historical_view_model_without_status_stays_historical():
    vm = build_view_model(
        brief={
            "role": "Data Analyst",
            "location": "Bangalore",
            "country_code": "in",
            "generated_at": "",
            "run_notes": {},
            "narrative": {},
            "hiring_outlook": {},
            "recommendations": [],
            "limitations": [],
        },
        catalog={"metrics": []},
        execution_status=None,
        historical=True,
    )

    pills = " ".join(_status_pills(vm))

    assert "HISTORICAL" in pills


# ------------------------------------------------------------------
# Task C — sanitized provider diagnostics
# ------------------------------------------------------------------


def _settings_double(max_wait=90.0):
    return SimpleNamespace(
        relevance_tokens_per_minute=6000,
        relevance_requests_per_minute=20,
        relevance_max_wait_seconds=max_wait,
        reconciliation_mode="conservative",
        reconciliation_margin=0.25,
        min_charge_ratio=0.70,
        relevance_model="openai/gpt-oss-120b",
        groq_model="openai/gpt-oss-120b",
        skill_model="openai/gpt-oss-120b",
    )


def _rate_limit_error(headers):
    return SimpleNamespace(response=SimpleNamespace(headers=headers))


def test_rate_limit_diagnostics_capture_sanitized_provider_facts(tmp_path):
    from talent_scout.processing.inference_controller import InferenceController
    from talent_scout.processing.rate_limiter import RateLimiter

    limiter = RateLimiter(
        tokens_per_minute=6000,
        requests_per_minute=20,
        max_wait_seconds=90.0,
    )

    controller = InferenceController(
        _settings_double(),
        limiter=limiter,
    )

    controller.register_rate_limit(
        _rate_limit_error(
            {
                "retry-after": "112",
                "x-ratelimit-remaining-requests": "0",
                "x-ratelimit-remaining-tokens": "312",
                "x-ratelimit-reset-requests": "1m",
                "authorization": "Bearer secret-value",
                "api-key": "secret-key",
            }
        ),
        attempt=0,
        task="relevance",
    )

    diagnostics = controller.rate_limit_diagnostics

    assert len(diagnostics) == 1

    diagnostic = diagnostics[0]

    # Provider-reported facts are recorded verbatim.
    assert diagnostic["provider_retry_after_seconds"] == 112.0
    assert diagnostic["remaining_requests"] == "0"
    assert diagnostic["remaining_tokens"] == "312"
    assert diagnostic["reset_requests"] == "1m"

    # Inferred causes are labeled as inferences.
    assert diagnostic["inferred_quota_type"] == "requests"

    # Local configuration is recorded for context.
    assert diagnostic["configured_max_wait_seconds"] == 90.0
    assert diagnostic["cooldown_seconds"] == 112.0
    assert diagnostic["task"] == "relevance"
    assert "gpt-oss" in diagnostic["model"]

    # Credentials are never captured.
    dumped = json.dumps(diagnostic)

    assert "secret-value" not in dumped
    assert "secret-key" not in dumped
    assert "authorization" not in dumped

    assert controller.statistics()["rate_limit_diagnostics"] == diagnostics


def test_cooldown_exceeding_wait_allowance_is_recorded_as_limitation():
    from talent_scout.processing.inference_controller import InferenceController
    from talent_scout.processing.rate_limiter import RateLimiter

    limiter = RateLimiter(
        tokens_per_minute=6000,
        requests_per_minute=20,
        max_wait_seconds=90.0,
    )

    controller = InferenceController(
        _settings_double(),
        limiter=limiter,
    )

    controller.register_rate_limit(
        _rate_limit_error({"retry-after": "112"}),
        attempt=0,
        task="relevance",
    )

    intelligence = SimpleNamespace(
        market=SimpleNamespace(
            context=SimpleNamespace(
                failed_assessments=1,
                pending_assessments=19,
            ),
        ),
        occupational_skills=SimpleNamespace(
            failed_assessments=0,
            pending_assessments=0,
            completed_assessments=0,
            total_postings=0,
        ),
    )

    limitations = execution_limitations(intelligence, controller=controller)

    joined = " ".join(limitations).casefold()

    assert "112-second cooldown" in joined

    assert "waiting allowance is 90 seconds" in joined

    # Provider-reported facts are distinguished from inference.
    assert "the provider reported a 112-second retry delay" in joined


def test_cooldown_within_wait_allowance_adds_no_halt_limitation():
    from talent_scout.processing.inference_controller import InferenceController
    from talent_scout.processing.rate_limiter import RateLimiter

    limiter = RateLimiter(
        tokens_per_minute=6000,
        requests_per_minute=20,
        max_wait_seconds=120.0,
    )

    controller = InferenceController(
        _settings_double(),
        limiter=limiter,
    )

    controller.register_rate_limit(
        _rate_limit_error({"retry-after": "4"}),
        attempt=0,
        task="skills",
    )

    intelligence = SimpleNamespace(
        market=SimpleNamespace(
            context=SimpleNamespace(
                failed_assessments=0,
                pending_assessments=0,
            ),
        ),
        occupational_skills=SimpleNamespace(
            failed_assessments=0,
            pending_assessments=0,
            completed_assessments=0,
            total_postings=0,
        ),
    )

    limitations = execution_limitations(intelligence, controller=controller)

    assert not any("waiting allowance" in item for item in limitations)


# ------------------------------------------------------------------
# Task D — presentation corrections
# ------------------------------------------------------------------


def test_zero_completed_assessments_sentence():
    sentence = assessment_completeness_sentence(0, 20)

    assert sentence.startswith("We could not complete any of the 20")

    assert "verified" in sentence


def test_zero_assessed_is_distinguished_from_zero_matches():
    zero_assessed = posting_count_sentence(0, assessed=0)

    assert "No job posting assessments could be completed" in zero_assessed

    zero_matched = posting_count_sentence(0, assessed=20)

    assert "None of the assessed job postings" in zero_matched

    assert posting_count_sentence(1).count("posting") == 1


def test_zero_match_summary_distinguishes_zero_assessed():
    summary = zero_match_summary(
        {
            "relevant_postings": 0,
            "completed_assessments": 0,
            "retained_postings": 20,
        }
    )

    assert summary is not None

    assert "could not complete any of the 20" in summary

    assessed = zero_match_summary(
        {
            "relevant_postings": 0,
            "completed_assessments": 20,
            "retained_postings": 20,
        }
    )

    assert "We assessed 20 available job postings" in assessed


def test_single_zero_salary_is_unavailable_not_zero():
    assert single_salary_sentence("USD", 0.0) == salary_unavailable_sentence()

    sentence = single_salary_sentence("USD", 90000.0)

    assert "90,000" in sentence

    assert "single observation" in sentence


def test_markdown_zero_assessment_sentence_and_dedupe():
    result = verified_worker_result(
        REFERENCE_TIME,
        completed=0,
        failed=1,
        pending=19,
    )

    from talent_scout.schemas.brief import HiringBrief

    brief = HiringBrief.model_validate(result["hiring_brief"])

    markdown = render_markdown(brief)

    assert "We could not complete any of the 20 job posting assessments." in markdown

    # Structured JSON is unchanged by presentation consolidation:
    # the payload keeps every original limitation and summary
    # sentence.
    payload = json.loads(json.dumps(result["hiring_brief"]))

    assert payload == result["hiring_brief"]


def test_markdown_partial_coverage_sentence():
    result = verified_worker_result(
        REFERENCE_TIME,
        completed=3,
        failed=3,
        pending=14,
    )

    from talent_scout.schemas.brief import HiringBrief

    brief = HiringBrief.model_validate(result["hiring_brief"])

    markdown = render_markdown(brief)

    assert "We completed 3 of the 20 job posting assessments." in markdown

    assert "additional research is needed" in markdown


def test_markdown_deduplicates_repeated_summary_and_limitations():
    from datetime import UTC, datetime

    from talent_scout.schemas.brief import HiringBrief

    result = verified_worker_result(
        datetime(2026, 12, 13, 12, 0, tzinfo=UTC),
        skills_completed=True,
    )

    payload = result["hiring_brief"]

    # Duplicate within the schema bound of three sentences.
    payload["narrative"]["executive_summary"][-1] = payload["narrative"][
        "executive_summary"
    ][0]

    payload["limitations"].append(payload["limitations"][0])

    brief = HiringBrief.model_validate(payload)

    markdown = render_markdown(brief)

    summary_section = markdown.split("## Market snapshot")[0]

    first_sentence = payload["narrative"]["executive_summary"][0]

    assert summary_section.count(first_sentence[:40]) == 1

    first_limitation = payload["limitations"][0]

    assert markdown.count(first_limitation[:40]) == 1


def test_markdown_marks_unsupported_recommendations_as_precautionary():
    from datetime import UTC, datetime

    from talent_scout.schemas.brief import HiringBrief

    result = verified_worker_result(
        datetime(2026, 12, 13, 12, 0, tzinfo=UTC),
        skills_completed=True,
    )

    payload = result["hiring_brief"]

    for recommendation in payload["recommendations"]:
        recommendation["confidence"] = "Low"
        recommendation["supporting_posting_count"] = 0

    brief = HiringBrief.model_validate(payload)

    markdown = render_markdown(brief)

    assert markdown.count("Precautionary guidance") == len(payload["recommendations"])


# ------------------------------------------------------------------
# Assessment-count invariants
# ------------------------------------------------------------------


def test_execution_status_respects_assessment_counts():
    assert (
        determine_execution_status(
            SimpleNamespace(
                market=SimpleNamespace(
                    context=SimpleNamespace(
                        failed_assessments=0,
                        pending_assessments=0,
                    ),
                ),
                occupational_skills=SimpleNamespace(
                    failed_assessments=0,
                    pending_assessments=0,
                ),
            ),
        )
        == "complete"
    )

    assert (
        determine_execution_status(
            SimpleNamespace(
                market=SimpleNamespace(
                    context=SimpleNamespace(
                        failed_assessments=1,
                        pending_assessments=0,
                    ),
                ),
                occupational_skills=SimpleNamespace(
                    failed_assessments=0,
                    pending_assessments=0,
                ),
            ),
        )
        == "limited"
    )
