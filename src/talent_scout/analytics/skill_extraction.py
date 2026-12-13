from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from talent_scout.analytics.evidence import validate_unique_postings
from talent_scout.analytics.skill_evidence import verify_posting_skills
from talent_scout.config import Settings
from talent_scout.processing.failure_policy import (
    FailureAction,
    classify_failure,
)
from talent_scout.processing.inference_batches import build_inference_batches
from talent_scout.processing.inference_budget import (
    InferenceBudget,
    InferenceBudgetExhausted,
)
from talent_scout.processing.inference_controller import InferenceController
from talent_scout.processing.inference_policy import InferenceTask
from talent_scout.processing.rate_limiter import (
    InferenceWaitExceeded,
    TokenReservationExceeded,
)
from talent_scout.processing.structured_inference import parse_structured_response
from talent_scout.prompts.skills import SKILL_EXTRACTION_PROMPT
from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.skills import (
    PostingSkillAssessment,
    SkillExtractionBatch,
)

logger = logging.getLogger(__name__)

SKILL_POLICY_VERSION = "3.1"


def unresolved_assessments(
    postings: list[JobPosting],
    reason: str,
    attempted: bool = False,
) -> list[PostingSkillAssessment]:
    return [
        PostingSkillAssessment(
            posting_id=posting.posting_id,
            execution_status="failed" if attempted else "pending",
            failure_reason=reason,
        )
        for posting in postings
    ]


def build_skill_messages(
    postings: list[JobPosting],
) -> list:
    payload = {
        "postings": [
            {
                "posting_id": posting.posting_id,
                "title": posting.title,
                "description": posting.description or "",
            }
            for posting in postings
        ]
    }

    return [
        SystemMessage(content=SKILL_EXTRACTION_PROMPT),
        HumanMessage(
            content=json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        ),
    ]


def validate_extraction_batch(
    batch: SkillExtractionBatch,
    postings: list[JobPosting],
) -> None:
    expected_ids = {posting.posting_id for posting in postings}

    actual_ids = [extraction.posting_id for extraction in batch.extractions]

    if len(actual_ids) != len(expected_ids):
        raise ValueError("Incorrect skill extraction count.")

    if len(actual_ids) != len(set(actual_ids)):
        raise ValueError("Duplicate extraction posting IDs.")

    if set(actual_ids) != expected_ids:
        raise ValueError("Skill extraction posting ID mismatch.")


def verify_batch(
    batch: SkillExtractionBatch,
    postings: list[JobPosting],
) -> list[PostingSkillAssessment]:
    validate_extraction_batch(batch, postings)

    extractions = {item.posting_id: item for item in batch.extractions}

    return [
        verify_posting_skills(
            posting,
            extractions[posting.posting_id],
        )
        for posting in postings
    ]


def extract_skill_batch(
    postings: list[JobPosting],
    structured_model,
    budget: InferenceBudget,
    controller: InferenceController,
    max_attempts: int = 2,
) -> list[PostingSkillAssessment]:
    if not postings:
        return []

    if not budget.available:
        return unresolved_assessments(
            postings,
            budget.halted_reason or "Skill inference budget exhausted.",
        )

    messages = build_skill_messages(postings)

    attempted = False
    split_required = False
    failure_reason = "Skill extraction failed."

    for attempt in range(max_attempts):
        if not budget.available:
            break

        try:
            reservation = controller.acquire(
                messages,
                task=InferenceTask.SKILLS,
                posting_count=len(postings),
            )

        except TokenReservationExceeded:
            failure_reason = "Skill batch exceeds the token reservation limit."
            split_required = True
            break

        except InferenceWaitExceeded:
            failure_reason = "Skill inference exceeded the permitted waiting time."
            budget.halt(failure_reason)
            break

        try:
            budget.consume()

        except InferenceBudgetExhausted:
            break

        except RuntimeError as exc:
            failure_reason = (
                f"Persistent inference reservation failed: {type(exc).__name__}."
            )
            budget.halt(failure_reason)
            break

        attempted = True

        invocation_started = time.perf_counter()

        controller.register_invocation(
            len(postings),
            task=InferenceTask.SKILLS,
            is_retry=(attempt > 0),
        )

        try:
            response = structured_model.invoke(messages)

            batch = parse_structured_response(
                response,
                SkillExtractionBatch,
                controller=controller,
                reservation=reservation,
            )

            controller.register_invocation_duration(
                time.perf_counter() - invocation_started,
                task=InferenceTask.SKILLS,
            )

            verified = verify_batch(
                batch,
                postings,
            )

            # Evidence verification succeeded: the request is
            # eligible for buffered reconciliation (no-op under
            # the conservative default).
            controller.authorize_reconciliation(reservation)

        except Exception as exc:
            controller.reject_reconciliation(reservation)

            failure = classify_failure(
                exc,
                batch_size=len(postings),
                attempt=attempt,
                max_attempts=max_attempts,
            )

            controller.register_failure(task=InferenceTask.SKILLS)

            if isinstance(exc, RateLimitError):
                controller.register_rate_limit(
                    exc,
                    attempt,
                    task=InferenceTask.SKILLS,
                )

            elif isinstance(
                exc,
                (APITimeoutError, APIConnectionError, APIStatusError),
            ):
                controller.limiter.defer(min(30.0, 2.0**attempt))

            if failure.reason == "unexpected_internal_failure":
                # Unexpected internal failures keep their own
                # classification, are never disguised as
                # provider failures, and are retried only
                # within the bounded attempt loop.
                failure_reason = f"Unexpected internal failure: {type(exc).__name__}."
                split_required = True

                logger.warning(
                    "Skill extraction validation failed | %s",
                    type(exc).__name__,
                )

                continue

            if failure.action is FailureAction.HALT and failure.reason not in {
                "request_token_budget_exceeded",
                "provider_request_rejected",
                "structured_response_attempts_exhausted",
            }:
                budget.halt(f"Skill inference halted: {failure.reason}.")
                break

            if failure.action in {FailureAction.RETRY, FailureAction.REPAIR} and (
                budget.available
            ):
                if failure.reason == "provider_rate_limit":
                    failure_reason = "Skill model rate limit reached."
                else:
                    failure_reason = f"Skill model temporary failure: {failure.reason}."

                if attempt + 1 >= max_attempts:
                    budget.halt(failure_reason)

                continue

            split_required = True
            failure_reason = f"Skill batch failed: {failure.reason}."
            break

        controller.register_success(task=InferenceTask.SKILLS)

        return verified

    if split_required and len(postings) > 1 and budget.available:
        midpoint = len(postings) // 2

        logger.info(
            "Splitting skill batch | %s -> %s + %s",
            len(postings),
            midpoint,
            len(postings) - midpoint,
        )

        left = extract_skill_batch(
            postings[:midpoint],
            structured_model,
            budget,
            controller,
            max_attempts,
        )

        right = extract_skill_batch(
            postings[midpoint:],
            structured_model,
            budget,
            controller,
            max_attempts,
        )

        return left + right

    return unresolved_assessments(
        postings,
        failure_reason,
        attempted=attempted,
    )


def build_skill_batches(
    postings: list[JobPosting],
    batch_size: int,
    max_characters: int,
) -> list[list[JobPosting]]:
    if batch_size < 1 or max_characters < 1:
        raise ValueError("Invalid skill batch configuration.")

    batches = []
    current = []
    current_characters = 0

    for posting in postings:
        size = (
            len(posting.posting_id)
            + len(posting.title)
            + len(posting.description or "")
            + 100
        )

        if current and (
            len(current) >= batch_size or current_characters + size > max_characters
        ):
            batches.append(current)
            current = []
            current_characters = 0

        current.append(posting)
        current_characters += size

    if current:
        batches.append(current)

    return batches


def extract_skills(
    postings: list[JobPosting],
    llm: BaseChatModel,
    settings: Settings,
    controller: InferenceController,
    budget: InferenceBudget,
    on_batch_complete: Callable[[list[PostingSkillAssessment]], None] | None = None,
    durable_store=None,
    completed_assessments: dict[str, PostingSkillAssessment] | None = None,
) -> list[PostingSkillAssessment]:
    """Extract skills with adaptive batches and durable recovery.

    Completed assessments supplied through ``completed_assessments``
    (typically restored from a durable checkpoint) are reused and
    only unresolved postings are processed. Every input posting is
    represented in the returned list, in original input order.
    """

    postings = validate_unique_postings(postings)

    if not postings:
        return []

    restored: dict[str, PostingSkillAssessment] = {}

    if completed_assessments:
        for posting_id, assessment in completed_assessments.items():
            if posting_id not in {posting.posting_id for posting in postings}:
                raise ValueError(
                    "Restored skill assessment references an unknown posting."
                )

            if assessment.execution_status == "completed":
                restored[posting_id] = assessment

    pending = [posting for posting in postings if posting.posting_id not in restored]

    try:
        structured_model = llm.with_structured_output(
            SkillExtractionBatch,
            method="json_schema",
            include_raw=True,
        )

    except Exception as exc:
        budget.halt(
            f"Skill structured output initialization failed: {type(exc).__name__}."
        )

        return unresolved_assessments(
            postings,
            budget.halted_reason,
        )

    planned_batches = list(
        build_inference_batches(
            pending,
            build_skill_messages,
            controller,
            task=InferenceTask.SKILLS,
            max_items=settings.skill_batch_size,
        )
    )

    oversized_count = sum(1 for batch in planned_batches if batch.oversized)

    if oversized_count:
        controller.register_oversized(oversized_count)

    controller.register_planned_batches(
        len(planned_batches),
        task=InferenceTask.SKILLS,
    )

    logger.info(
        "Skill batching planned | batches=%s | sizes=%s | oversized=%s",
        len(planned_batches),
        [len(batch.items) for batch in planned_batches],
        oversized_count,
    )

    stage_started = time.perf_counter()

    assessments: dict[str, PostingSkillAssessment] = dict(restored)

    for index, planned in enumerate(planned_batches, start=1):
        batch = list(planned.items)

        logger.info(
            "Skill batch %s/%s | postings=%s | estimated_tokens=%s | "
            "remaining calls=%s",
            index,
            len(planned_batches),
            len(batch),
            planned.estimated_tokens,
            budget.remaining_calls,
        )

        if planned.oversized:
            results = unresolved_assessments(
                batch,
                "Skill request exceeded the configured token allowance.",
            )

        elif budget.available:
            results = extract_skill_batch(
                postings=batch,
                structured_model=structured_model,
                budget=budget,
                controller=controller,
                max_attempts=settings.skill_max_attempts,
            )

        else:
            results = unresolved_assessments(
                batch,
                budget.halted_reason or "Skill inference budget exhausted.",
            )

        assessments.update({result.posting_id: result for result in results})

        if durable_store is not None:
            completed = [
                result for result in results if result.execution_status == "completed"
            ]

            if completed:
                durable_store.update(completed)

        if on_batch_complete is not None:
            on_batch_complete(results)

    controller.register_stage_duration(
        time.perf_counter() - stage_started,
        task=InferenceTask.SKILLS,
    )

    return [assessments[posting.posting_id] for posting in postings]
