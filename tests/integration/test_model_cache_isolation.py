"""Model-scoped durable cache isolation tests (hybrid specialization).

A model change must never silently restore assessments produced by
a different model. These tests exercise the production durable
checkpoint stores with provider-boundary doubles only.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from talent_scout.config import Settings
from talent_scout.processing.durable_assessments import CheckpointMismatchError
from talent_scout.processing.recovery import (
    create_relevance_store,
    create_skill_store,
    relevance_model_name,
    skill_model_name,
)
from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.relevance import ConstraintAssessment, PostingAssessment
from talent_scout.schemas.retrieval import RelevanceDecision
from talent_scout.schemas.search import SearchPlan
from talent_scout.schemas.skills import PostingSkillAssessment

REFERENCE_TIME = datetime(2025, 6, 1, 12, 0, 0, tzinfo=UTC)

DESCRIPTION = "Analyse datasets with SQL and Python."

PLAN = SearchPlan(
    primary_title="Data Analyst",
    title_variants=["Data Analyst"],
    location="London",
    country_code="gb",
    lookback_days=30,
    target_postings=100,
    minimum_postings=20,
)

THREAD_ID = "9a1b2c3d-4e5f-4a6b-8c7d-1e2f3a4b5c6d"


def make_settings(tmp_path: Path, **updates) -> Settings:
    # Optional model fields are explicitly empty so the fingerprint
    # behavior under test cannot be overridden by the developer's
    # local .env values.
    return Settings(
        groq_api_key="test-key",
        groq_model="openai/gpt-oss-120b",
        relevance_model="openai/gpt-oss-20b",
        skill_model="",
        synthesis_model="",
    ).model_copy(
        update={
            "checkpoint_root": str(tmp_path / "checkpoints"),
            **updates,
        },
    )


def make_posting(index: int) -> JobPosting:
    return JobPosting(
        posting_id=f"posting-{index:05d}",
        source_id=f"source-{index:05d}",
        title="Data Analyst",
        company="Acme Analytics",
        location="London",
        country_code="gb",
        description=DESCRIPTION,
        created_at=REFERENCE_TIME - timedelta(days=2),
        retrieved_at=REFERENCE_TIME,
        search_title="data analyst",
        search_attempt=0,
    )


def completed_decision(posting: JobPosting) -> RelevanceDecision:
    return RelevanceDecision(
        posting_id=posting.posting_id,
        verdict="relevant",
        reason="Supported by posting text.",
        execution_status="completed",
        assessment=PostingAssessment(
            posting_id=posting.posting_id,
            occupation=ConstraintAssessment(
                status="match",
                evidence="Data Analyst",
                reason="Title matches.",
            ),
            geography=ConstraintAssessment(
                status="match",
                evidence="London",
                reason="Location matches.",
            ),
            seniority=ConstraintAssessment(
                status="not_applicable",
                evidence="",
                reason="Not specified.",
            ),
            work_mode=ConstraintAssessment(
                status="not_applicable",
                evidence="",
                reason="Not specified.",
            ),
            active_vacancy=ConstraintAssessment(
                status="match",
                evidence=DESCRIPTION,
                reason="Active description.",
            ),
            requirements=[],
        ),
    )


def completed_skill_assessment(posting: JobPosting) -> PostingSkillAssessment:
    return PostingSkillAssessment(
        posting_id=posting.posting_id,
        execution_status="completed",
        skills=[],
        rejected_mentions=0,
    )


def test_relevance_model_change_invalidates_checkpoint(tmp_path):
    settings = make_settings(tmp_path)

    postings = [make_posting(0)]

    store = create_relevance_store(
        settings.checkpoint_root,
        THREAD_ID,
        0,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    store.completed[postings[0].posting_id] = completed_decision(postings[0])
    store.persist()

    changed = make_settings(tmp_path, relevance_model="qwen/qwen3.8-27b")

    restored = create_relevance_store(
        changed.checkpoint_root,
        THREAD_ID,
        0,
        settings=changed,
        plan=PLAN,
        postings=postings,
    )

    with pytest.raises(CheckpointMismatchError):
        restored.restore()


def test_skill_model_change_invalidates_checkpoint(tmp_path):
    settings = make_settings(tmp_path, relevance_model="qwen/qwen3.8-27b")

    postings = [make_posting(0)]

    store = create_skill_store(
        settings.checkpoint_root,
        THREAD_ID,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    store.completed[postings[0].posting_id] = completed_skill_assessment(
        postings[0],
    )
    store.persist()

    changed = make_settings(tmp_path, skill_model="openai/gpt-oss-20b")

    restored = create_skill_store(
        changed.checkpoint_root,
        THREAD_ID,
        settings=changed,
        plan=PLAN,
        postings=postings,
    )

    with pytest.raises(CheckpointMismatchError):
        restored.restore()


def test_same_model_checkpoint_restores(tmp_path):
    settings = make_settings(tmp_path)

    postings = [make_posting(0)]

    store = create_skill_store(
        settings.checkpoint_root,
        THREAD_ID,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    store.completed[postings[0].posting_id] = completed_skill_assessment(
        postings[0],
    )
    store.persist()

    restored = create_skill_store(
        settings.checkpoint_root,
        THREAD_ID,
        settings=settings,
        plan=PLAN,
        postings=postings,
    )

    assert restored.restore() == 1


def test_legacy_configuration_keeps_historical_fingerprints():
    # Legacy deployments reused the relevance model for skills, so
    # both fingerprints must keep using the same resolved identity.
    settings = make_settings(Path("."))

    assert skill_model_name(settings) == relevance_model_name(settings)


def test_skill_override_changes_skill_fingerprint_only(tmp_path):
    base = make_settings(tmp_path, relevance_model="qwen/qwen3.8-27b")

    overridden = make_settings(
        tmp_path,
        relevance_model="qwen/qwen3.8-27b",
        skill_model="openai/gpt-oss-20b",
    )

    assert skill_model_name(base) == "qwen/qwen3.8-27b"
    assert skill_model_name(overridden) == "openai/gpt-oss-20b"
    assert relevance_model_name(overridden) == relevance_model_name(base)
    assert skill_model_name(overridden) != skill_model_name(base)
