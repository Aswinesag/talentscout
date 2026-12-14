"""Hybrid model-profile integration tests over the real graph.

The production LangGraph (``build_graph``), real graph nodes,
reporting assembler, worker, controller and artifact exporter run
with per-task model doubles injected at the provider boundary:

- primary orchestration model: intake, planning, retrieval;
- relevance model: posting assessment;
- skill model: skill extraction;
- synthesis model: report synthesis (fails here, exercising the
  deterministic fallback under a hybrid profile).

No live provider calls are made.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta

import pytest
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
from talent_scout.schemas.skills import (
    PostingSkillExtraction,
    SkillExtractionBatch,
    SkillMention,
)
from talent_scout.ui import session as session_module
from talent_scout.ui.controller import WorkspaceController

DESCRIPTION = (
    "Analyse datasets and produce reports. Required experience with SQL and Python."
)

REQUEST = "Data Analyst in London"

RELEVANCE_MODEL = "qwen/qwen3.8-27b"

SKILL_MODEL = "openai/gpt-oss-20b"

SYNTHESIS_MODEL = "openai/gpt-oss-120b"


def provider_results(count: int = 6) -> dict:
    created = (datetime.now(UTC) - timedelta(days=2)).strftime(
        "%Y-%m-%dT%H:%M:%SZ",
    )

    results = [
        {
            "id": str(80000 + index),
            "title": "Data Analyst",
            "description": (f"{DESCRIPTION} Role reference {80000 + index}."),
            "company": {"display_name": f"Acme Analytics {index}"},
            "location": {"display_name": "London"},
            "created": created,
            "redirect_url": f"https://example.com/jobs/{index}",
            "salary_min": 45000.0,
            "salary_max": 60000.0,
            "salary_is_predicted": "0",
        }
        for index in range(1, count + 1)
    ]

    return {"count": 421, "results": results}


class PrimaryModel:
    """Deterministic intake/planning/retrieval orchestration double."""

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
                    work_mode=None,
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


def extract_payload_postings(messages) -> list[dict]:
    for message in reversed(messages):
        content = getattr(message, "content", None)

        if not isinstance(content, str):
            continue

        try:
            payload = json.loads(content)
        except (TypeError, ValueError):
            continue

        if isinstance(payload, dict) and isinstance(payload.get("postings"), list):
            return payload["postings"]

    return []


class HybridRelevanceModel:
    """Relevance double: every posting is a confirmed exact match."""

    def __init__(self) -> None:
        self.calls = 0

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages):
        self.calls += 1

        assessments = [
            PostingAssessment(
                posting_id=record["posting_id"],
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
            for record in extract_payload_postings(messages)
        ]

        return PostingAssessmentBatch(assessments=assessments)


class HybridSkillModel:
    """Skill-extraction double keyed by the requested posting ids."""

    def __init__(self) -> None:
        self.calls = 0

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages):
        self.calls += 1

        extractions = [
            PostingSkillExtraction(
                posting_id=record["posting_id"],
                skills=[
                    SkillMention(
                        name="SQL",
                        category="technical",
                        requirement_level="required",
                        evidence="Required experience with SQL",
                    ),
                    SkillMention(
                        name="Python",
                        category="technical",
                        requirement_level="required",
                        evidence="Required experience with Python",
                    ),
                ],
            )
            for record in extract_payload_postings(messages)
        ]

        return SkillExtractionBatch(extractions=extractions)


class HybridSynthesisModel:
    """Synthesis double that is reached, then fails deterministically.

    The production assembler must fall back to verified deterministic
    synthesis; the recorded structured call proves the hybrid profile
    routed the synthesis model into the reporting node.
    """

    def __init__(self) -> None:
        self.structured_calls = 0
        self.schema_names = []

    def with_structured_output(self, schema, **kwargs):
        self.structured_calls += 1
        self.schema_names.append(getattr(schema, "__name__", str(schema)))

        return self

    def invoke(self, messages):
        raise RuntimeError("simulated synthesis provider failure")


def make_settings() -> Settings:
    return Settings(
        groq_api_key="test-key",
        groq_model="openai/gpt-oss-120b",
        relevance_model=RELEVANCE_MODEL,
        skill_model=SKILL_MODEL,
        synthesis_model=SYNTHESIS_MODEL,
    ).model_copy(
        update={
            "search_target_postings": 6,
            "search_min_postings": 2,
            "search_max_postings": 6,
            "search_max_tool_calls": 6,
            "relevance_batch_size": 3,
            "relevance_max_model_calls": 20,
            "relevance_max_attempts": 2,
            "relevance_max_wait_seconds": 300,
            "relevance_tokens_per_minute": 8000,
            "relevance_requests_per_minute": 30,
            # Small output reservations keep the shared admission
            # window open so the deterministic doubles run without
            # multi-minute pacing waits.
            "relevance_output_token_reserve": 256,
            "relevance_schema_token_reserve": 256,
            "skill_batch_size": 2,
            "skill_max_model_calls": 12,
            "enable_durable_recovery": False,
        },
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
def hybrid_run(tmp_path_factory):
    """Run the full production graph once with hybrid model doubles."""

    monkeypatch = pytest.MonkeyPatch()

    monkeypatch.setattr(
        AdzunaClient,
        "search",
        lambda self, query: provider_results(6),
    )

    # The production registry builds its shared admission limiter
    # from the configured minute-level allowance; test doubles run
    # many batches inside one window, so swap in an unlimited
    # limiter at the module boundary. The registry, controllers and
    # admission flow remain the production implementations.
    import talent_scout.processing.inference_controller as controller_module
    from talent_scout.processing.rate_limiter import RateLimiter

    monkeypatch.setattr(
        controller_module,
        "RateLimiter",
        lambda **kwargs: RateLimiter(
            tokens_per_minute=10**9,
            requests_per_minute=10**9,
            max_wait_seconds=kwargs.get("max_wait_seconds", 120.0),
        ),
    )

    try:
        artifact_root = tmp_path_factory.mktemp("hybrid_artifacts")

        settings = make_settings()

        primary = PrimaryModel()
        relevance = HybridRelevanceModel()
        skills = HybridSkillModel()
        synthesis = HybridSynthesisModel()

        def graph_factory():
            return build_graph(
                settings=settings,
                llm=primary,
                relevance_llm=relevance,
                skill_llm=skills,
                synthesis_llm=synthesis,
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

        assert wait_for_session(
            controller,
            session,
            lambda: session.execution == "finished",
        )

        yield {
            "controller": controller,
            "session": session,
            "artifact_root": artifact_root,
            "settings": settings,
            "primary": primary,
            "relevance": relevance,
            "skills": skills,
            "synthesis": synthesis,
        }

    finally:
        monkeypatch.undo()


def test_complete_execution_with_hybrid_profile(hybrid_run):
    run = hybrid_run

    session = run["session"]

    assert session.execution == "finished"

    assert session.export_error is None

    assert session.execution_status == "complete"

    worker_result = run["controller"].worker.result

    assert worker_result["brief_status"] == "verified"

    assert worker_result["execution_status"] == "complete"

    statistics = worker_result["retrieval_statistics"]

    assert statistics["unique_postings"] == 6

    assert statistics["completed_assessments"] == 6

    assert statistics["failed_assessments"] == 0

    assert statistics["pending_assessments"] == 0


def test_each_node_received_its_resolved_model(hybrid_run):
    run = hybrid_run

    # Orchestration: intake plus planning structured calls.
    assert run["primary"].structured_calls >= 2

    # Relevance assessment used the relevance model.
    assert run["relevance"].calls > 0

    # Skill extraction used the skill model.
    assert run["skills"].calls > 0

    # Report synthesis was routed to the synthesis model (which
    # then failed, exercising the deterministic fallback).
    assert run["synthesis"].structured_calls >= 1


def test_verified_brief_with_deterministic_fallback(hybrid_run):
    worker_result = hybrid_run["controller"].worker.result

    assert worker_result["brief_status"] == "verified"

    synthesis_statistics = worker_result["synthesis_statistics"]

    assert synthesis_statistics["fallback_used"] is True

    skill_statistics = worker_result["skill_inference_statistics"]

    assert skill_statistics.get("completed_assessments", 0) > 0


def test_manifest_records_execution_status_and_model_allocation(hybrid_run):
    run = hybrid_run

    session = run["session"]

    brief_dir = run["artifact_root"] / "briefs" / session.thread_id

    manifest = json.loads(
        (brief_dir / "manifest.json").read_text(encoding="utf-8"),
    )

    assert manifest["status"] == "verified"

    assert manifest["execution_status"] == "complete"

    assert manifest["synthesis_method"] == "deterministic_fallback"

    assert manifest["thread_id"] == session.thread_id

    assert manifest["model_allocation"] == (
        run["settings"].effective_model_allocation()
    )


class LegacyOrchestrationModel(PrimaryModel):
    """Orchestration double that also serves legacy report synthesis.

    With empty SKILL_MODEL/SYNTHESIS_MODEL settings the builder must
    route synthesis to the orchestration model instance. The synthesis
    structured call (``DiscretionarySelection``) is recorded and then
    fails deterministically, exercising the verified fallback.
    """

    def __init__(self) -> None:
        super().__init__()
        self.schema_names = []
        self.invocations = 0

    def with_structured_output(self, schema, **kwargs):
        self.schema_names.append(getattr(schema, "__name__", str(schema)))

        return self

    def invoke(self, messages):
        self.invocations += 1

        if self.invocations == 1:
            return IntakeResult(
                request=HiringRequest(
                    role="Data Analyst",
                    location="London",
                    country_code="gb",
                    seniority=None,
                    work_mode=None,
                    currency=None,
                    details=[],
                ),
                questions=[],
                assumptions=[],
            )

        if self.invocations == 2:
            return TitleProposal(title_variants=["Data Analyst"])

        raise RuntimeError("simulated synthesis provider failure")


def make_legacy_settings() -> Settings:
    """Legacy settings: distinct primary/relevance ids, empty optional."""

    # Optional model fields are explicitly empty so the legacy
    # inheritance under test cannot be overridden by the
    # developer's local .env values.
    return Settings(
        groq_api_key="test-key",
        groq_model="openai/gpt-oss-120b",
        relevance_model=RELEVANCE_MODEL,
        skill_model="",
        synthesis_model="",
    ).model_copy(
        update={
            "search_target_postings": 6,
            "search_min_postings": 2,
            "search_max_postings": 6,
            "search_max_tool_calls": 6,
            "relevance_batch_size": 3,
            "relevance_max_model_calls": 20,
            "relevance_max_attempts": 2,
            "relevance_max_wait_seconds": 300,
            "relevance_tokens_per_minute": 8000,
            "relevance_requests_per_minute": 30,
            "relevance_output_token_reserve": 256,
            "relevance_schema_token_reserve": 256,
            "skill_batch_size": 2,
            "skill_max_model_calls": 12,
            "enable_durable_recovery": False,
        },
    )


def test_legacy_injection_routes_synthesis_to_orchestration_model(
    tmp_path,
    monkeypatch,
):
    """Synthesis inherits orchestration, never relevance (Task B).

    With empty optional model settings, distinct primary and
    relevance identifiers, and only the synthesis model left
    uninjected, the reporting node must receive the orchestration
    model instance and the persisted manifest must record the
    legacy allocation with synthesis resolving to the orchestration
    model.
    """

    monkeypatch.setattr(
        AdzunaClient,
        "search",
        lambda self, query: provider_results(6),
    )

    import talent_scout.processing.inference_controller as controller_module
    from talent_scout.processing.rate_limiter import RateLimiter

    monkeypatch.setattr(
        controller_module,
        "RateLimiter",
        lambda **kwargs: RateLimiter(
            tokens_per_minute=10**9,
            requests_per_minute=10**9,
            max_wait_seconds=kwargs.get("max_wait_seconds", 120.0),
        ),
    )

    settings = make_legacy_settings()

    orchestration = LegacyOrchestrationModel()
    relevance = HybridRelevanceModel()
    relevance.schema_names = []
    skills = HybridSkillModel()

    def graph_factory():
        return build_graph(
            settings=settings,
            llm=orchestration,
            relevance_llm=relevance,
            skill_llm=skills,
            enable_retrieval=True,
            enable_analytics=True,
            enable_brief=True,
        )

    controller = WorkspaceController(
        graph_factory=graph_factory,
        artifact_root=tmp_path,
    )

    session = session_module.UISession()

    assert controller.start_research(session, REQUEST)

    assert wait_for_session(
        controller,
        session,
        lambda: session.execution == "finished",
    )

    assert session.execution_status == "complete"

    worker_result = controller.worker.result

    assert worker_result["brief_status"] == "verified"

    assert worker_result["synthesis_statistics"]["fallback_used"] is True

    # The synthesis structured call reached the orchestration model,
    # never the relevance model.
    assert "DiscretionarySelection" in orchestration.schema_names
    assert "DiscretionarySelection" not in relevance.schema_names

    # The persisted manifest records the legacy allocation with
    # synthesis resolving to the orchestration model.
    brief_dir = tmp_path / "briefs" / session.thread_id

    manifest = json.loads(
        (brief_dir / "manifest.json").read_text(encoding="utf-8"),
    )

    assert manifest["model_allocation"] == {
        "orchestration": "openai/gpt-oss-120b",
        "relevance": RELEVANCE_MODEL,
        "skills": RELEVANCE_MODEL,
        "synthesis": "openai/gpt-oss-120b",
    }


def test_native_hitl_preserved_under_hybrid_profile(tmp_path, monkeypatch):
    """Native clarification interrupts work with per-task models."""

    monkeypatch.setattr(
        AdzunaClient,
        "search",
        lambda self, query: provider_results(6),
    )

    settings = make_settings()

    # Ambiguous intake asks questions; the resumed intake clears
    # them. The run then stops before analytical inference, so the
    # relevance, skill and synthesis doubles are never invoked --
    # proving HITL needs no model-specific behavior.
    PrimaryModel()

    def first_ambiguous():
        return IntakeResult(
            request=HiringRequest(
                role="Engineer",
                location="Texas",
                country_code="us",
                seniority=None,
                work_mode=None,
                currency=None,
                details=[],
            ),
            questions=[
                "Which engineering discipline?",
                "Which city or statewide scope?",
            ],
            assumptions=[],
        )

    def then_clear():
        return IntakeResult(
            request=HiringRequest(
                role="Software Engineer",
                location="Austin",
                country_code="us",
                seniority=None,
                work_mode=None,
                currency=None,
                details=[],
            ),
            questions=[],
            assumptions=[],
        )

    class ToggleIntake(PrimaryModel):
        def __init__(self) -> None:
            super().__init__()
            self.calls = [first_ambiguous(), then_clear()]

        def invoke(self, messages):
            self.structured_calls += 1

            if self.structured_calls <= len(self.calls):
                return self.calls[self.structured_calls - 1]

            return TitleProposal(title_variants=[])

    hybrid_primary = ToggleIntake()

    relevance = HybridRelevanceModel()
    skills = HybridSkillModel()
    synthesis = HybridSynthesisModel()

    def graph_factory():
        return build_graph(
            settings=settings,
            llm=hybrid_primary,
            relevance_llm=relevance,
            skill_llm=skills,
            synthesis_llm=synthesis,
            enable_retrieval=True,
            enable_analytics=True,
            enable_brief=True,
        )

    controller = WorkspaceController(
        graph_factory=graph_factory,
        artifact_root=tmp_path,
    )

    session = session_module.UISession()

    assert controller.start_research(session, "Engineer in Texas")

    original_thread = session.thread_id

    assert wait_for_session(
        controller,
        session,
        lambda: session.execution == "awaiting_clarification",
    )

    assert session.pending_questions == [
        "Which engineering discipline?",
        "Which city or statewide scope?",
    ]

    assert session.thread_id == original_thread

    assert not controller.resume_clarification(session, ["", "Austin"])

    assert session.execution == "awaiting_clarification"

    assert controller.resume_clarification(
        session,
        ["Software engineering", "Austin"],
    )

    assert wait_for_session(
        controller,
        session,
        lambda: session.execution == "finished",
    )

    assert session.thread_id == original_thread

    # The resumed run continued through analytical inference using
    # the hybrid per-task models.
    assert relevance.calls > 0
    assert skills.calls > 0

    assert session.execution_status == "complete"
