from __future__ import annotations

import json
import logging
from collections.abc import Callable

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    PermissionDeniedError,
    RateLimitError,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from talent_scout.analytics.evidence import validate_unique_postings
from talent_scout.analytics.skill_evidence import verify_posting_skills
from talent_scout.config import Settings
from talent_scout.processing.inference_budget import InferenceBudget
from talent_scout.processing.inference_controller import InferenceController
from talent_scout.processing.rate_limiter import (
    InferenceWaitExceeded,
    TokenReservationExceeded,
)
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
            controller.acquire(messages)

        except TokenReservationExceeded:
            failure_reason = "Skill batch exceeds the token reservation limit."
            split_required = True
            break

        except InferenceWaitExceeded:
            failure_reason = "Skill inference exceeded the permitted waiting time."
            budget.halt(failure_reason)
            break

        budget.consume()
        attempted = True

        try:
            response = structured_model.invoke(messages)

            batch = SkillExtractionBatch.model_validate(response)

            verified = verify_batch(
                batch,
                postings,
            )

        except (AuthenticationError, PermissionDeniedError):
            controller.register_failure()

            failure_reason = "Skill model authentication failed."
            budget.halt(failure_reason)
            break

        except RateLimitError as exc:
            controller.register_failure()

            controller.register_rate_limit(
                exc,
                attempt,
            )

            failure_reason = "Skill model rate limit reached."

            if attempt + 1 >= max_attempts:
                budget.halt(failure_reason)

            continue

        except (APIConnectionError, APITimeoutError):
            controller.register_failure()

            controller.limiter.defer(min(30.0, 2.0**attempt))

            failure_reason = "Skill model connection or timeout failure."

            if attempt + 1 >= max_attempts:
                budget.halt(failure_reason)

            continue

        except APIStatusError as exc:
            controller.register_failure()

            status_code = exc.status_code

            failure_reason = f"Skill model returned HTTP {status_code}."

            if status_code in {400, 413, 422}:
                split_required = True
                break

            if status_code >= 500:
                controller.limiter.defer(min(30.0, 2.0**attempt))

                if attempt + 1 >= max_attempts:
                    budget.halt(failure_reason)

                continue

            budget.halt(failure_reason)
            break

        except Exception as exc:
            controller.register_failure()

            failure_reason = f"Invalid skill extraction: {type(exc).__name__}."

            logger.warning(
                "Skill extraction validation failed | %s",
                type(exc).__name__,
            )

            split_required = True
            continue

        controller.register_success()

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
) -> list[PostingSkillAssessment]:
    postings = validate_unique_postings(postings)

    if not postings:
        return []

    try:
        structured_model = llm.with_structured_output(
            SkillExtractionBatch,
            method="json_schema",
        )

    except Exception as exc:
        budget.halt(
            f"Skill structured output initialization failed: {type(exc).__name__}."
        )

        return unresolved_assessments(
            postings,
            budget.halted_reason,
        )

    batches = build_skill_batches(
        postings,
        batch_size=settings.skill_batch_size,
        max_characters=settings.skill_max_batch_characters,
    )

    assessments = {}

    for index, batch in enumerate(batches, start=1):
        logger.info(
            "Skill batch %s/%s | postings=%s | remaining calls=%s",
            index,
            len(batches),
            len(batch),
            budget.remaining_calls,
        )

        results = extract_skill_batch(
            postings=batch,
            structured_model=structured_model,
            budget=budget,
            controller=controller,
            max_attempts=settings.skill_max_attempts,
        )

        assessments.update({result.posting_id: result for result in results})

        if on_batch_complete is not None:
            on_batch_complete(results)

    return [assessments[posting.posting_id] for posting in postings]
