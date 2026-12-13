"""Live execution-status propagation regression (Phase 6.6).

Reproduces the exact confirmed live outcome of thread
``5eb41b9c-6333-4a03-9d27-4a2b12183521`` offline, using the real
production LangGraph, reporting assembler, worker, controller and
artifact exporter. Provider calls are replaced with deterministic
boundary doubles only.

Live outcome under reproduction:

- 20 retained postings, one retrieval attempt (retention cap 20).
- 3 completed, 3 failed, 14 pending relevance assessments.
- 0 confirmed exact matches, 1 occupational posting.
- Provider-reported cooldown of 1558s against a 300s wait allowance.
- Verified hiring brief produced by deterministic fallback synthesis.

Before the correction the exported manifest contained
``execution_status: null`` because the reporting assembler returned
``execution_status`` without declaring it in ``ScoutState``; LangGraph
drops undeclared keys from node updates, so the value never reached
graph state, the worker terminal event, the session, or the manifest.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from groq import RateLimitError
from langchain_core.messages import AIMessage

from talent_scout.config import Settings
from talent_scout.graph.builder import build_graph
from talent_scout.providers.adzuna import AdzunaClient
from talent_scout.schemas.clarification import IntakeResult
from talent_scout.schemas.relevance import (
    ConstraintAssessment,
    PostingAssessment,
    PostingAssessmentBatch,
)
from talent_scout.schemas.request import HiringRequest
from talent_scout.schemas.search import TitleProposal
from talent_scout.ui import session as session_module
from talent_scout.ui.components.overview import _status_pills
from talent_scout.ui.controller import WorkspaceController
from talent_scout.ui.view_models import build_view_model

THREAD_ID_PROVENANCE = "5eb41b9c-6333-4a03-9d27-4a2b12183521"

DESCRIPTION = (
    "Analyse datasets and produce reports. Required experience "
    "with SQL and Python. Hybrid working available in London."
)

REQUEST = "Data Analyst in London, hybrid working"


# ---------------------------------------------------------------------------
# Provider-boundary doubles
# ---------------------------------------------------------------------------


def provider_results(count: int = 20) -> dict:
    """Adzuna-shaped provider response with unique, recent postings."""

    created = (datetime.now(UTC) - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")

    results = [
        {
            "id": str(70000 + index),
            "title": "Data Analyst",
            "description": (f"{DESCRIPTION} Role reference {70000 + index}."),
            "company": {"display_name": f"Acme Analytics {index}"},
            "location": {"display_name": "London"},
            "created": created,
            "redirect_url": f"https://example.com/jobs/{index}",
            "salary_min": None,
            "salary_max": None,
            "salary_is_predicted": "0",
        }
        for index in range(1, count + 1)
    ]

    return {"count": 421, "results": results}


class PrimaryModel:
    """Deterministic intake/planning/retrieval model double."""

    def __init__(self) -> None:
        self.structured_calls = 0

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages):
        self.structured_calls += 1

        if self.structured_calls == 1:
            return IntakeResult(
                request=HiringRequest(
                    role="Data Analyst",
                    location="London",
                    country_code="gb",
                    seniority=None,
                    work_mode="hybrid",
                    currency=None,
                    details=[],
                ),
                questions=[],
                assumptions=[],
            )

        if self.structured_calls == 2:
            return TitleProposal(title_variants=["Data Analyst"])

        raise AssertionError("Unexpected structured model call.")

    def bind_tools(self, tools):
        return RetrievalAgent(tools[0].name)


class RetrievalAgent:
    """Bound retrieval model: one approved tool call, then silence."""

    def __init__(self, tool_name: str) -> None:
        self.tool_name = tool_name
        self.turns = 0

    def invoke(self, messages):
        self.turns += 1

        if self.turns == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": self.tool_name,
                        "args": {"title": "Data Analyst", "page": 1},
                        "id": "call_retrieval_1",
                        "type": "tool_call",
                    }
                ],
            )

        return AIMessage(content="Retrieval complete.")


def rate_limit_error() -> RateLimitError:
    """Real provider exception shape with the live retry-after header."""

    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
    )

    response = httpx.Response(
        429,
        headers={"retry-after": "1558"},
        request=request,
    )

    return RateLimitError(
        "Rate limit reached for model on tokens per minute (TPM).",
        response=response,
        body=None,
    )


def assessment_for(posting_id: str, position: int) -> PostingAssessment:
    """First posting: occupational match but not an exact match.

    The plan carries ``work_mode="hybrid"``; the assessment reports the
    work mode as uncertain, so the exact-match verdict is uncertain
    while the occupational verdict stays relevant. Later batch-1
    postings are grounded occupation mismatches.
    """

    if position == 0:
        return PostingAssessment(
            posting_id=posting_id,
            occupation=ConstraintAssessment(
                status="match",
                evidence="Analyse datasets",
                reason="Occupation supported by posting text.",
            ),
            geography=ConstraintAssessment(
                status="match",
                evidence="London",
                reason="Geography supported by posting text.",
            ),
            seniority=ConstraintAssessment(
                status="not_applicable",
                evidence="",
                reason="Seniority was not specified.",
            ),
            work_mode=ConstraintAssessment(
                status="unknown",
                evidence="Hybrid working",
                reason="Work mode is mentioned but not confirmed.",
            ),
            active_vacancy=ConstraintAssessment(
                status="match",
                evidence="produce reports",
                reason="Posting describes an active vacancy.",
            ),
            requirements=[],
        )

    return PostingAssessment(
        posting_id=posting_id,
        occupation=ConstraintAssessment(
            status="mismatch",
            evidence="produce reports",
            reason="The posting describes a different occupation.",
        ),
        geography=ConstraintAssessment(
            status="match",
            evidence="London",
            reason="Geography supported by posting text.",
        ),
        seniority=ConstraintAssessment(
            status="not_applicable",
            evidence="",
            reason="Seniority was not specified.",
        ),
        work_mode=ConstraintAssessment(
            status="not_applicable",
            evidence="",
            reason="Work mode was not specified.",
        ),
        active_vacancy=ConstraintAssessment(
            status="match",
            evidence="produce reports",
            reason="Posting describes an active vacancy.",
        ),
        requirements=[],
    )


class DegradedRelevanceModel:
    """First batch succeeds; the second hits a hard provider cooldown."""

    def __init__(self) -> None:
        self.calls = 0

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages):
        self.calls += 1

        if self.calls == 1:
            payload = json.loads(messages[1].content)

            assessments = [
                assessment_for(record["posting_id"], position)
                for position, record in enumerate(payload["postings"])
            ]

            return PostingAssessmentBatch(assessments=assessments)

        raise rate_limit_error()


# ---------------------------------------------------------------------------
# Test harness
# ---------------------------------------------------------------------------


def make_settings() -> Settings:
    settings = Settings()

    return settings.model_copy(
        update={
            "search_target_postings": 15,
            "search_min_postings": 5,
            "search_max_postings": 20,
            "search_max_tool_calls": 6,
            "relevance_batch_size": 3,
            "relevance_max_model_calls": 20,
            "relevance_max_attempts": 2,
            "relevance_max_wait_seconds": 300,
            "skill_batch_size": 2,
            "skill_max_model_calls": 12,
            "enable_durable_recovery": False,
        }
    )


def wait_for_session(controller, session, predicate, timeout=90.0):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        controller.consume_events(session)

        if predicate():
            return True

        time.sleep(0.01)

    controller.consume_events(session)

    return False


@pytest.fixture(scope="module")
def live_run(tmp_path_factory):
    """Run the full production graph once with degraded provider doubles."""

    monkeypatch = pytest.MonkeyPatch()

    monkeypatch.setattr(
        AdzunaClient,
        "search",
        lambda self, query: provider_results(20),
    )

    try:
        artifact_root = tmp_path_factory.mktemp("artifacts")

        settings = make_settings()

        def graph_factory():
            return build_graph(
                settings=settings,
                llm=PrimaryModel(),
                relevance_llm=DegradedRelevanceModel(),
                enable_retrieval=True,
                enable_analytics=True,
                enable_brief=True,
            )

        controller = WorkspaceController(
            graph_factory=graph_factory,
            artifact_root=artifact_root,
        )

        session = session_module.UISession()

        assert controller.start_research(session, REQUEST)

        # Duplicate submission prevention while the worker is active.
        assert not controller.start_research(session, REQUEST)

        assert wait_for_session(
            controller,
            session,
            lambda: session.execution == "finished",
        )

        yield controller, session, artifact_root

    finally:
        monkeypatch.undo()


# ---------------------------------------------------------------------------
# Assertions across every boundary
# ---------------------------------------------------------------------------


def test_limited_execution_status_propagates_to_every_boundary(live_run):
    controller, session, artifact_root = live_run

    assert session.execution == "finished"

    assert session.export_error is None

    # A fresh live run is never historical and never UNKNOWN.
    assert session.execution_status == "limited"

    worker_result = controller.worker.result

    assert worker_result["brief_status"] == "verified"

    assert worker_result["execution_status"] == "limited"

    # Adapted session result keeps the same value.
    assert session.result["execution_status"] == "limited"

    # Exact live assessment-count distribution.
    statistics = worker_result["retrieval_statistics"]

    assert statistics["unique_postings"] == 20

    assert statistics["completed_assessments"] == 3

    assert statistics["failed_assessments"] == 3

    assert statistics["pending_assessments"] == 14

    assert statistics["relevant_postings"] == 0

    assert len(worker_result["occupational_postings"]) == 1

    # Retrieval stopped legitimately at the retention cap; the
    # assessment coverage is incomplete because failed and pending
    # assessments remain.
    assert statistics["coverage"] == "incomplete"

    skill_statistics = worker_result["skill_inference_statistics"]

    assert skill_statistics.get("completed_assessments", 0) == 0


def test_manifest_and_brief_persist_with_limited_status(live_run):
    controller, session, artifact_root = live_run

    brief_dir = artifact_root / "briefs" / session.thread_id

    manifest = json.loads(
        (brief_dir / "manifest.json").read_text(encoding="utf-8"),
    )

    # The exact live defect: execution_status was null in the manifest.
    assert manifest["status"] == "verified"

    assert manifest["execution_status"] == "limited"

    assert manifest["synthesis_method"] == "deterministic_fallback"

    assert manifest["thread_id"] == session.thread_id

    assert (brief_dir / "hiring_brief.json").exists()

    assert (brief_dir / "hiring_brief.md").exists()

    # The exported trio is discoverable for artifact replay.
    from talent_scout.ui.adapters import list_replay_candidates

    candidates = list_replay_candidates(artifact_root)

    assert (session.thread_id, candidates and candidates[0][1]) == (
        session.thread_id,
        next((label for name, label in candidates if name == session.thread_id), None),
    )


def test_rendered_frontend_shows_verified_and_limited(live_run):
    controller, session, _ = live_run

    result = session.result

    view_model = build_view_model(
        brief=result["hiring_brief"],
        catalog=result["evidence_catalog"],
        verification=result.get("brief_verification"),
        execution_status=session.execution_status,
        run_notes_source=result.get("run_notes_source"),
        historical=False,
    )

    pills = _status_pills(view_model)

    joined = " ".join(pills)

    assert "BRIEF VERIFIED" in joined

    assert "EXECUTION LIMITED" in joined

    assert "STATUS NOT RECORDED" not in joined

    assert "UNKNOWN" not in joined

    assert view_model.brief_verified

    completed, retained = (
        view_model.run_notes.get("completed_assessments"),
        view_model.run_notes.get("retained_postings"),
    )

    assert completed == 3

    assert retained == 20

    # The primary executive summary is composed from the actual
    # validated values, not a hardcoded example.
    summary = " ".join(view_model.executive_summary)

    assert summary.startswith(
        "We completed three of the 20 job posting assessments, "
        "but none could be confirmed as matching your hiring "
        "requirements."
    )

    assert (
        "There is insufficient evidence to establish reliable "
        "compensation or skill recommendations." in summary
    )


def test_limitations_record_cooldown_and_incomplete_coverage(live_run):
    controller, session, _ = live_run

    limitations = [
        item.casefold() for item in session.result["hiring_brief"]["limitations"]
    ]

    joined = " ".join(limitations)

    # The provider cooldown exceeding the configured wait allowance
    # and the incomplete assessment coverage must both be recorded.
    assert "cooldown" in joined or "wait" in joined

    assert "incomplete" in joined or "pending" in joined
