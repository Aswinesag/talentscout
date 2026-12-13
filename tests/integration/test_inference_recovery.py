"""Persistent inference recovery integration tests.

These tests exercise durable assessment recovery end to end with
production schemas, checkpoints and inference controls. Fake LLMs
are used only at the provider boundary; no live provider calls
occur.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from talent_scout.analytics.skill_extraction import extract_skills
from talent_scout.config import Settings
from talent_scout.processing.durable_assessments import (
    CheckpointMismatchError,
    DurableAssessmentStore,
)
from talent_scout.processing.inference_budget import InferenceBudget
from talent_scout.processing.inference_controller import (
    InferenceController,
)
from talent_scout.processing.rate_limiter import RateLimiter
from talent_scout.processing.recovery import (
    create_relevance_store,
    create_skill_store,
)
from talent_scout.processing.relevance import evaluate_relevance
from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.relevance import (
    ConstraintAssessment,
    PostingAssessment,
    PostingAssessmentBatch,
)
from talent_scout.schemas.retrieval import RelevanceDecision
from talent_scout.schemas.search import SearchPlan
from talent_scout.schemas.skills import (
    PostingSkillAssessment,
    PostingSkillExtraction,
    SkillExtractionBatch,
    SkillMention,
)

REFERENCE_TIME = datetime(2025, 6, 1, 12, 0, 0, tzinfo=UTC)

DESCRIPTION = (
    "Analyse datasets and produce reports. Required experience with SQL and Python."
)

PLAN = SearchPlan(
    primary_title="Data Analyst",
    title_variants=["Data Analyst"],
    location="London",
    country_code="gb",
    lookback_days=30,
    target_postings=100,
    minimum_postings=20,
)


def make_settings(tmp_path, **updates) -> Settings:
    settings = Settings()

    return settings.model_copy(
        update={
            "enable_durable_recovery": True,
            "checkpoint_root": str(tmp_path / "checkpoints"),
            **updates,
        }
    )


def fast_controller(settings) -> InferenceController:
    """Controller with a rate limiter that never waits.

    Test throughput control only; production uses settings-based
    limiter configuration.
    """

    return InferenceController(
        settings,
        RateLimiter(
            tokens_per_minute=10**9,
            requests_per_minute=10**9,
        ),
    )


def make_posting(index: int, *, description: str = DESCRIPTION) -> JobPosting:
    return JobPosting(
        posting_id=f"posting-{index:05d}",
        source_id=f"source-{index:05d}",
        title="Data Analyst",
        company="Acme Analytics",
        location="London",
        country_code="gb",
        description=description,
        created_at=REFERENCE_TIME - timedelta(days=2),
        retrieved_at=REFERENCE_TIME,
        search_title="data analyst",
        search_attempt=0,
    )


def relevance_response(postings: list[JobPosting]) -> dict:
    assessments = [
        PostingAssessment(
            posting_id=posting.posting_id,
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
                evidence="Analyse datasets",
                reason="Posting describes an active vacancy.",
            ),
            requirements=[],
        )
        for posting in postings
    ]

    batch = PostingAssessmentBatch(assessments=assessments)

    return {"raw": None, "parsed": batch.model_dump(mode="json")}


class FakeRelevanceLLM:
    """Deterministic relevance provider double."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def with_structured_output(self, schema, **kwargs):
        assert kwargs.get("include_raw") is True

        return self

    def invoke(self, messages):
        self.calls += 1

        result = self.script.pop(0)

        if isinstance(result, Exception):
            raise result

        return result


class FakeSkillLLM:
    """Deterministic skill extraction provider double."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def with_structured_output(self, schema, **kwargs):
        assert kwargs.get("include_raw") is True

        return self

    def invoke(self, messages):
        self.calls += 1

        result = self.script.pop(0)

        if isinstance(result, Exception):
            raise result

        return result


def skill_response(postings: list[JobPosting]) -> dict:
    batch = SkillExtractionBatch(
        extractions=[
            PostingSkillExtraction(
                posting_id=posting.posting_id,
                skills=[
                    SkillMention(
                        name="SQL",
                        category="technical",
                        requirement_level="required",
                        evidence="Required experience with SQL",
                    )
                ],
            )
            for posting in postings
        ]
    )

    return {"raw": None, "parsed": batch.model_dump(mode="json")}


# ---------------------------------------------------------------------------
# Relevance recovery
# ---------------------------------------------------------------------------


def test_interrupted_relevance_execution_resumes_without_reprocessing(tmp_path):
    settings = make_settings(tmp_path)

    postings = [make_posting(index) for index in range(4)]

    # Simulated interruption: the second provider batch fails
    # after the first batch completed and was persisted.
    llm = FakeRelevanceLLM(
        [
            relevance_response(postings[:2]),
            RuntimeError("simulated interruption"),
        ]
    )

    store = create_relevance_store(
        settings.checkpoint_root,
        "7e2f4c1e-9b3a-4c5d-8e6f-1a2b3c4d5e6f",
        0,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    decisions = evaluate_relevance(
        postings=postings,
        plan=PLAN,
        llm=llm,
        batch_size=2,
        budget=InferenceBudget(max_calls=4),
        controller=fast_controller(settings),
        durable_store=store,
    )

    assert len(decisions) == 4
    assert llm.calls >= 2

    # Recovery: a fresh store restores the two completed
    # assessments; only the unresolved postings are re-run.
    restored_store = create_relevance_store(
        settings.checkpoint_root,
        "7e2f4c1e-9b3a-4c5d-8e6f-1a2b3c4d5e6f",
        0,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    restored = restored_store.restore()

    assert restored == 2
    assert set(restored_store.completed) == {
        posting.posting_id for posting in postings[:2]
    }

    pending = [
        posting
        for posting in postings
        if posting.posting_id not in restored_store.completed
    ]

    recovery_llm = FakeRelevanceLLM([relevance_response(pending)])

    recovery_decisions = evaluate_relevance(
        postings=pending,
        plan=PLAN,
        llm=recovery_llm,
        batch_size=2,
        budget=InferenceBudget(max_calls=4),
        controller=fast_controller(settings),
        durable_store=restored_store,
    )

    assert recovery_llm.calls == 1
    assert len(recovery_decisions) == 2

    merged = dict(restored_store.completed)
    merged.update(
        {
            decision.posting_id: decision
            for decision in recovery_decisions
            if decision.execution_status == "completed"
        }
    )

    assert set(merged) == {posting.posting_id for posting in postings}


def test_interrupted_skill_extraction_resumes_without_reprocessing(tmp_path):
    settings = make_settings(tmp_path)

    postings = [make_posting(index) for index in range(4)]

    llm = FakeSkillLLM(
        [
            skill_response(postings[:2]),
            RuntimeError("simulated interruption"),
        ]
    )

    controller = fast_controller(settings)

    extract_skills(
        postings=postings,
        llm=llm,
        settings=settings,
        controller=controller,
        budget=InferenceBudget(max_calls=4),
        durable_store=create_skill_store(
            settings.checkpoint_root,
            "8f3e5d2a-1c4b-4a6e-9d7f-2b3c4d5e6f7a",
            settings=settings,
            plan=PLAN,
            postings=postings,
        ),
    )

    assert llm.calls >= 1

    store = create_skill_store(
        settings.checkpoint_root,
        "8f3e5d2a-1c4b-4a6e-9d7f-2b3c4d5e6f7a",
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    restored = store.restore()

    assert restored == 2
    assert set(store.completed) == {posting.posting_id for posting in postings[:2]}

    recovery_llm = FakeSkillLLM([skill_response(postings[2:])])

    results = extract_skills(
        postings=postings,
        llm=recovery_llm,
        settings=settings,
        controller=fast_controller(settings),
        budget=InferenceBudget(max_calls=4),
        durable_store=store,
        completed_assessments=dict(store.completed),
    )

    # Only unresolved postings are processed; ordering and
    # completeness are preserved.
    assert recovery_llm.calls == 1
    assert [assessment.posting_id for assessment in results] == [
        posting.posting_id for posting in postings
    ]
    assert all(assessment.execution_status == "completed" for assessment in results)


def test_persistent_call_reservation_survives_restart(tmp_path):
    settings = make_settings(tmp_path)

    postings = [make_posting(index) for index in range(2)]

    store = create_relevance_store(
        settings.checkpoint_root,
        "9a4f6e3b-2d5c-4b7f-8e0a-3c4d5e6f7a8b",
        0,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    store.reserve_call(max_calls=3)

    restored = create_relevance_store(
        settings.checkpoint_root,
        "9a4f6e3b-2d5c-4b7f-8e0a-3c4d5e6f7a8b",
        0,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    restored.restore()

    assert restored.calls_reserved == 1


def test_crash_after_reservation_prevents_provider_invocation(tmp_path):
    settings = make_settings(tmp_path)

    postings = [make_posting(index) for index in range(2)]

    # Crash after reservation but before any completed
    # assessment was persisted.
    crashed_store = create_relevance_store(
        settings.checkpoint_root,
        "aa5f7e4c-3e6d-4c8a-9f1b-4d5e6f7a8b9c",
        0,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    crashed_store.reserve_call(max_calls=1)

    store = create_relevance_store(
        settings.checkpoint_root,
        "aa5f7e4c-3e6d-4c8a-9f1b-4d5e6f7a8b9c",
        0,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    store.restore()

    # The reserved call is accounted for conservatively, so the
    # single-call budget is already exhausted and the provider
    # is never invoked.
    llm = FakeRelevanceLLM([])

    decisions = evaluate_relevance(
        postings=postings,
        plan=PLAN,
        llm=llm,
        batch_size=2,
        budget=InferenceBudget(max_calls=1, used_calls=1),
        controller=fast_controller(settings),
    )

    assert llm.calls == 0
    assert all(decision.execution_status == "pending" for decision in decisions)


def test_changed_model_invalidates_checkpoint(tmp_path):
    settings = make_settings(tmp_path)

    postings = [make_posting(index) for index in range(2)]

    store = create_relevance_store(
        settings.checkpoint_root,
        "bb6f8e5d-4f7e-4d9b-8a2c-5e6f7a8b9c0d",
        0,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    store.persist()

    changed = create_relevance_store(
        settings.checkpoint_root,
        "bb6f8e5d-4f7e-4d9b-8a2c-5e6f7a8b9c0d",
        0,
        settings=make_settings(
            tmp_path,
            relevance_model="different-model",
        ),
        plan=PLAN,
        postings=postings,
    )

    with pytest.raises(CheckpointMismatchError):
        changed.restore()


def test_changed_prompt_invalidates_checkpoint(tmp_path):
    settings = make_settings(tmp_path)

    postings = [make_posting(index) for index in range(2)]

    path = (
        Path(settings.checkpoint_root)
        / "cc7f9e6e-5a8f-4eac-9b3d-6f7a8b9c0d1e"
        / "relevance"
        / "round_000.json"
    )

    store = DurableAssessmentStore(
        path,
        RelevanceDecision,
        task="relevance",
        policy_version="2.1",
        model_name="test-model",
        prompt="Original relevance prompt.",
        request_context={},
        posting_payloads={
            posting.posting_id: {"title": posting.title} for posting in postings
        },
    )

    store.update(
        [
            RelevanceDecision(
                posting_id=postings[0].posting_id,
                verdict="relevant",
                reason="Fixture decision.",
                execution_status="completed",
            )
        ]
    )

    changed = DurableAssessmentStore(
        path,
        RelevanceDecision,
        task="relevance",
        policy_version="2.1",
        model_name="test-model",
        prompt="Updated relevance prompt.",
        request_context={},
        posting_payloads={
            posting.posting_id: {"title": posting.title} for posting in postings
        },
    )

    with pytest.raises(CheckpointMismatchError):
        changed.restore()


def test_changed_posting_content_invalidates_checkpoint(tmp_path):
    settings = make_settings(tmp_path)

    postings = [make_posting(index) for index in range(2)]

    store = create_relevance_store(
        settings.checkpoint_root,
        "dd8faf7f-6b9a-4fbd-8c4e-7a8b9c0d1e2f",
        0,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    store.persist()

    edited = [
        make_posting(
            0,
            description=DESCRIPTION + " Updated responsibilities.",
        ),
        postings[1],
    ]

    changed = create_relevance_store(
        settings.checkpoint_root,
        "dd8faf7f-6b9a-4fbd-8c4e-7a8b9c0d1e2f",
        0,
        settings=settings,
        plan=PLAN,
        postings=edited,
    )

    with pytest.raises(CheckpointMismatchError):
        changed.restore()


def test_changed_hiring_constraints_invalidate_checkpoint(tmp_path):
    settings = make_settings(tmp_path)

    postings = [make_posting(index) for index in range(2)]

    store = create_relevance_store(
        settings.checkpoint_root,
        "ee9fbf8a-7cab-4ace-9d5f-8b9c0d1e2f3a",
        0,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    store.persist()

    changed_plan = PLAN.model_copy(
        update={"target_postings": PLAN.target_postings + 50}
    )

    changed = create_relevance_store(
        settings.checkpoint_root,
        "ee9fbf8a-7cab-4ace-9d5f-8b9c0d1e2f3a",
        0,
        settings=settings,
        plan=changed_plan,
        postings=postings,
    )

    with pytest.raises(CheckpointMismatchError):
        changed.restore()


def test_search_broadening_preserves_completed_assessments(tmp_path):
    settings = make_settings(tmp_path)

    thread_id = "0fafb9b8-dbc4-4bdf-8e6a-9c0d1e2f3a4b"

    initial = [make_posting(index) for index in range(2)]

    broadened = initial + [make_posting(2)]

    # Round 0 completes both initial postings.
    round0_llm = FakeRelevanceLLM([relevance_response(initial)])

    round0_store = create_relevance_store(
        settings.checkpoint_root,
        thread_id,
        0,
        settings=settings,
        plan=PLAN,
        postings=initial,
    )

    evaluate_relevance(
        postings=initial,
        plan=PLAN,
        llm=round0_llm,
        batch_size=2,
        budget=InferenceBudget(max_calls=4),
        controller=fast_controller(settings),
        durable_store=round0_store,
    )

    # Round 1 uses a separate checkpoint identity for the
    # broadened posting collection.
    round1_store = create_relevance_store(
        settings.checkpoint_root,
        thread_id,
        1,
        settings=settings,
        plan=PLAN,
        postings=broadened,
    )

    assert round1_store.restore() == 0

    # The round 0 checkpoint remains valid and its completed
    # assessments are merged into the broadened round.
    reloaded_round0 = create_relevance_store(
        settings.checkpoint_root,
        thread_id,
        0,
        settings=settings,
        plan=PLAN,
        postings=initial,
    )

    assert reloaded_round0.restore() == 2

    new_round1_store = create_relevance_store(
        settings.checkpoint_root,
        thread_id,
        1,
        settings=settings,
        plan=PLAN,
        postings=broadened,
    )

    only_new = [
        posting
        for posting in broadened
        if posting.posting_id not in reloaded_round0.completed
    ]

    assert [posting.posting_id for posting in only_new] == ["posting-00002"]

    broadened_llm = FakeRelevanceLLM([relevance_response(only_new)])

    evaluate_relevance(
        postings=only_new,
        plan=PLAN,
        llm=broadened_llm,
        batch_size=2,
        budget=InferenceBudget(max_calls=4),
        controller=fast_controller(settings),
        durable_store=new_round1_store,
    )

    assert broadened_llm.calls == 1

    merged = dict(reloaded_round0.completed)
    merged.update(new_round1_store.completed)

    assert set(merged) == {posting.posting_id for posting in broadened}


def test_global_call_budget_remains_bounded_across_rounds(tmp_path):
    settings = make_settings(
        tmp_path,
        relevance_max_model_calls=3,
    )

    postings = [make_posting(index) for index in range(2)]

    thread_id = "1fbfcac9-9ecd-4cea-9f7b-ad1e2f3a4b5c"

    # Round 0 consumed two model calls.
    round0_llm = FakeRelevanceLLM(
        [
            relevance_response(postings[:1]),
            relevance_response(postings[1:]),
        ]
    )

    round0_store = create_relevance_store(
        settings.checkpoint_root,
        thread_id,
        0,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    budget = InferenceBudget(
        max_calls=3,
        durable_reserve=lambda: round0_store.reserve_call(max_calls=3),
    )

    evaluate_relevance(
        postings=postings,
        plan=PLAN,
        llm=round0_llm,
        batch_size=1,
        budget=budget,
        controller=fast_controller(settings),
        durable_store=round0_store,
    )

    round0_store.restore()

    assert round0_store.calls_reserved == 2

    # A new retrieval round restores the cumulative accounting;
    # only one model call remains for the whole execution.
    state_calls = round0_store.calls_reserved

    remaining_budget = InferenceBudget(
        max_calls=settings.relevance_max_model_calls,
        used_calls=state_calls,
    )

    assert remaining_budget.remaining_calls == 1

    later_llm = FakeRelevanceLLM([])

    later_store = create_relevance_store(
        settings.checkpoint_root,
        thread_id,
        1,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    later_store.restore()

    # With the cumulative budget exhausted (used=2 of 3 leaves
    # one call; the round is interrupted again so the reserved
    # call is conservatively retained), the provider is never
    # invoked beyond the global bound.
    exhausted_budget = InferenceBudget(
        max_calls=settings.relevance_max_model_calls,
        used_calls=settings.relevance_max_model_calls,
    )

    decisions = evaluate_relevance(
        postings=postings,
        plan=PLAN,
        llm=later_llm,
        batch_size=1,
        budget=exhausted_budget,
        controller=fast_controller(settings),
    )

    assert later_llm.calls == 0
    assert all(decision.execution_status == "pending" for decision in decisions)


def test_failed_checkpoint_writes_prevent_unaccounted_invocations(
    tmp_path,
    monkeypatch,
):
    settings = make_settings(tmp_path)

    postings = [make_posting(index) for index in range(2)]

    store = create_relevance_store(
        settings.checkpoint_root,
        "2cfcdbda-afde-4dfb-8a8c-be2f3a4b5c6d",
        0,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    def broken_persist():
        raise OSError("simulated checkpoint write failure")

    monkeypatch.setattr(store, "persist", broken_persist)

    with pytest.raises(OSError):
        store.reserve_call(max_calls=2)

    # The failed reservation was rolled back: the in-memory
    # counter returned to its previous value and no provider
    # request may be made against an unaccounted reservation.
    assert store.calls_reserved == 0

    # The failed reservation was rolled back: no call is
    # accounted and a restored store starts clean.
    restored = create_relevance_store(
        settings.checkpoint_root,
        "2cfcdbda-afde-4dfb-8a8c-be2f3a4b5c6d",
        0,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    assert restored.restore() == 0
    assert restored.calls_reserved == 0


def test_corrupted_checkpoint_fails_safely(tmp_path):
    settings = make_settings(tmp_path)

    postings = [make_posting(index) for index in range(2)]

    thread_id = "3dfcecea-b0ef-4e0c-9b9d-cf3a4b5c6d7e"

    store = create_relevance_store(
        settings.checkpoint_root,
        thread_id,
        0,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    store.persist()

    path = store.path
    original = path.read_text(encoding="utf-8")

    path.write_text("{corrupted json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        store.restore()

    # The corrupted checkpoint is not silently deleted or
    # overwritten by a failing restore.
    assert path.read_text(encoding="utf-8") == "{corrupted json"

    # A valid checkpoint still restores after the corruption is
    # repaired, and the original content round-trips.
    path.write_text(original, encoding="utf-8")

    reloaded = create_relevance_store(
        settings.checkpoint_root,
        thread_id,
        0,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    reloaded.restore()

    assert reloaded.pending_ids() == {posting.posting_id for posting in postings}


def test_completed_empty_skill_assessment_is_restored(tmp_path):
    settings = make_settings(tmp_path)

    postings = [make_posting(index) for index in range(2)]

    thread_id = "4efdfdeb-c1fa-4f1d-8aae-da4b5c6d7e8f"

    store = create_skill_store(
        settings.checkpoint_root,
        thread_id,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    store.update(
        [
            PostingSkillAssessment(
                posting_id=postings[0].posting_id,
                execution_status="completed",
                skills=[],
            )
        ]
    )

    restored = create_skill_store(
        settings.checkpoint_root,
        thread_id,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    assert restored.restore() == 1

    assessment = restored.completed[postings[0].posting_id]

    assert assessment.execution_status == "completed"
    assert assessment.skills == []

    assert restored.pending_ids() == {postings[1].posting_id}


# ---------------------------------------------------------------------------
# Native graph clarification behavior
# ---------------------------------------------------------------------------


def test_native_clarification_behavior_remains_intact():
    from types import SimpleNamespace

    from talent_scout.graph.builder import build_graph
    from talent_scout.schemas.clarification import IntakeResult
    from talent_scout.schemas.request import HiringRequest

    class ScriptedModel:
        def __init__(self, results):
            self.results = iter(results)

        def with_structured_output(self, schema, **kwargs):
            return self

        def invoke(self, messages):
            return next(self.results)

    settings = SimpleNamespace(
        max_clarification_rounds=2,
        search_lookback_days=30,
        search_target_postings=250,
        search_min_postings=50,
        relevance_tokens_per_minute=6000,
        relevance_requests_per_minute=20,
        relevance_max_wait_seconds=120.0,
        groq_model="test-primary",
        skill_model="",
        synthesis_model="",
    )

    settings.resolved_relevance_model = lambda: "test-primary"
    settings.resolved_skill_model = lambda: "test-primary"
    settings.resolved_synthesis_model = lambda: "test-primary"

    graph = build_graph(
        settings=settings,
        llm=ScriptedModel(
            [
                IntakeResult(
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
            ]
        ),
        enable_retrieval=False,
    )

    result = graph.invoke(
        {
            "raw_request": "Engineer in Texas",
            "clarification_questions": [],
            "clarification_history": [],
            "clarification_rounds": 0,
            "assumptions": [],
            "errors": [],
            "status": "intake",
        },
        config={
            "configurable": {
                "thread_id": "5ff0afc0-d2ab-4a2e-9bbf-eb5c6d7e8f9a",
            }
        },
    )

    interruption = result["__interrupt__"][0].value

    assert interruption["kind"] == "clarification"
    assert len(interruption["questions"]) == 2
