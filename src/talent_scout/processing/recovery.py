"""Durable assessment recovery checkpoint organization.

Checkpoint layout (single-writer per thread):

    artifacts/checkpoints/<thread_id>/
        relevance/round_000.json
        skills.json
        execution_metadata.json

Thread identifiers are canonical UUIDs. The store performs
atomic writes; concurrent writers to the same checkpoint are
not supported.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from talent_scout.config import Settings
from talent_scout.processing.durable_assessments import (
    DurableAssessmentStore,
)
from talent_scout.processing.persistence import atomic_write_json
from talent_scout.processing.relevance import build_posting_payload
from talent_scout.processing.relevance_policy import POLICY_VERSION
from talent_scout.prompts.relevance import RELEVANCE_PROMPT
from talent_scout.prompts.skills import SKILL_EXTRACTION_PROMPT
from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.retrieval import RelevanceDecision
from talent_scout.schemas.search import SearchPlan
from talent_scout.schemas.skills import PostingSkillAssessment

logger = logging.getLogger(__name__)

RELEVANCE_TASK = "relevance"
SKILL_TASK = "skills"


class RecoveryIdentityError(ValueError):
    """The supplied thread identifier is not a canonical UUID."""


def canonical_thread_id(value: object) -> str:
    """Validate and canonicalize a thread identifier."""

    try:
        return str(UUID(str(value)))

    except (ValueError, AttributeError, TypeError) as exc:
        raise RecoveryIdentityError(
            "Thread identifier must be a canonical UUID."
        ) from exc


def checkpoint_directory(base: Path | str, thread_id: str) -> Path:
    return Path(base) / canonical_thread_id(thread_id)


def relevance_checkpoint_path(
    base: Path | str,
    thread_id: str,
    round_index: int,
) -> Path:
    if round_index < 0:
        raise ValueError("Relevance round index cannot be negative.")

    return (
        checkpoint_directory(base, thread_id)
        / "relevance"
        / f"round_{round_index:03d}.json"
    )


def skill_checkpoint_path(base: Path | str, thread_id: str) -> Path:
    return checkpoint_directory(base, thread_id) / "skills.json"


def execution_metadata_path(base: Path | str, thread_id: str) -> Path:
    return checkpoint_directory(base, thread_id) / "execution_metadata.json"


def relevance_model_name(settings: Settings) -> str:
    return settings.relevance_model.strip() or settings.groq_model


def hiring_constraint_context(plan: SearchPlan) -> dict:
    return {"search_plan": plan.model_dump(mode="json")}


def create_relevance_store(
    base: Path | str,
    thread_id: str,
    round_index: int,
    *,
    settings: Settings,
    plan: SearchPlan,
    postings: list[JobPosting],
) -> DurableAssessmentStore[RelevanceDecision]:
    """Build a durable store for one retrieval round.

    The fingerprint covers the task, assessment policy,
    model identity, prompt, schemas, hiring constraints and
    the exact posting payloads of this round. Search
    broadening changes the posting collection and therefore
    receives a separate checkpoint identity.
    """

    return DurableAssessmentStore(
        relevance_checkpoint_path(base, thread_id, round_index),
        RelevanceDecision,
        task=RELEVANCE_TASK,
        policy_version=POLICY_VERSION,
        model_name=relevance_model_name(settings),
        prompt=RELEVANCE_PROMPT,
        request_context=hiring_constraint_context(plan),
        posting_payloads={
            posting.posting_id: build_posting_payload(posting) for posting in postings
        },
    )


def create_skill_store(
    base: Path | str,
    thread_id: str,
    *,
    settings: Settings,
    plan: SearchPlan,
    postings: list[JobPosting],
) -> DurableAssessmentStore[PostingSkillAssessment]:
    """Build a durable store for skill extraction."""

    return DurableAssessmentStore(
        skill_checkpoint_path(base, thread_id),
        PostingSkillAssessment,
        task=SKILL_TASK,
        policy_version="3.1",
        model_name=relevance_model_name(settings),
        prompt=SKILL_EXTRACTION_PROMPT,
        request_context={
            "role": plan.primary_title,
            "location": plan.location,
            "country_code": plan.country_code,
        },
        posting_payloads={
            posting.posting_id: {
                "posting_id": posting.posting_id,
                "title": posting.title,
                "description": posting.description or "",
            }
            for posting in postings
        },
    )


def write_execution_metadata(path: Path, payload: dict) -> None:
    record = {
        "version": 1,
        "updated_at": datetime.now(UTC).isoformat(),
        **payload,
    }

    try:
        atomic_write_json(path, record)

    except Exception as exc:
        logger.warning(
            "Execution metadata persistence failed: %s",
            type(exc).__name__,
        )


def read_execution_metadata(path: Path) -> dict | None:
    if not Path(path).exists():
        return None

    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))

    except (OSError, ValueError):
        return None

    return data if isinstance(data, dict) else None
