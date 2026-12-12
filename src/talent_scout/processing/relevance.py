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

from talent_scout.config import get_settings
from talent_scout.processing.batching import (
    build_batches,
)
from talent_scout.processing.inference_budget import (
    InferenceBudget,
)
from talent_scout.processing.inference_controller import (
    InferenceController,
)
from talent_scout.processing.posting_signals import (
    detect_ai_training_role,
    detect_non_vacancy,
    infer_work_mode,
)
from talent_scout.processing.rate_limiter import (
    InferenceWaitExceeded,
    TokenReservationExceeded,
    parse_retry_after,
)
from talent_scout.processing.relevance_policy import (
    POLICY_VERSION,
    requirement_key,
    resolve_assessment,
)
from talent_scout.prompts.relevance import RELEVANCE_PROMPT
from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.relevance import (
    ConstraintAssessment,
    PostingAssessment,
    PostingAssessmentBatch,
)
from talent_scout.schemas.retrieval import RelevanceDecision
from talent_scout.schemas.search import SearchPlan

logger = logging.getLogger(__name__)

MAX_DESCRIPTION_CHARACTERS = 2000


def build_posting_payload(
    posting: JobPosting,
) -> dict:
    description = posting.description

    truncated = len(description) > MAX_DESCRIPTION_CHARACTERS

    if truncated:
        half = MAX_DESCRIPTION_CHARACTERS // 2

        description = (
            description[:half] + "\n[OMITTED MIDDLE SECTION]\n" + description[-half:]
        )

    return {
        "posting_id": posting.posting_id,
        "title": posting.title,
        "company": posting.company,
        "location": posting.location,
        "country_code": posting.country_code,
        "description": description,
        "description_truncated": truncated,
        "work_mode": infer_work_mode(
            posting.title,
            posting.description,
        ),
        "contract_type": posting.contract_type,
    }


def uncertain_decision(
    posting: JobPosting,
    reason: str,
) -> RelevanceDecision:
    return RelevanceDecision(
        posting_id=posting.posting_id,
        verdict="uncertain",
        occupational_verdict="uncertain",
        reason=reason,
        policy_version=POLICY_VERSION,
    )


def normalize_evidence(value: str) -> str:
    return " ".join(value.casefold().split())


def verify_evidence(
    constraint: ConstraintAssessment,
    posting: JobPosting,
) -> ConstraintAssessment:
    """Downgrade unsupported model assertions."""

    if constraint.status not in {"match", "mismatch"}:
        return constraint

    evidence = normalize_evidence(constraint.evidence)

    payload = build_posting_payload(posting)

    source_fields = [
        normalize_evidence(str(value))
        for key, value in payload.items()
        if key
        not in {
            "posting_id",
            "description_truncated",
            "country_code",
            "work_mode",
        }
        and value is not None
    ]

    if evidence and any(evidence in source for source in source_fields):
        return constraint

    return ConstraintAssessment(
        status="unknown",
        evidence="",
        reason="Model assertion lacked a verifiable source excerpt.",
    )


def apply_deterministic_checks(
    assessment: PostingAssessment,
    posting: JobPosting,
    plan: SearchPlan,
) -> PostingAssessment:
    fields = (
        "occupation",
        "geography",
        "seniority",
        "work_mode",
        "active_vacancy",
    )

    updates = {
        field: verify_evidence(
            getattr(assessment, field),
            posting,
        )
        for field in fields
    }

    requirements = [
        item.model_copy(
            update={
                "assessment": verify_evidence(
                    item.assessment,
                    posting,
                )
            }
        )
        for item in assessment.requirements
    ]

    updates["requirements"] = requirements

    non_vacancy = detect_non_vacancy(posting.description)

    if non_vacancy:
        updates["active_vacancy"] = ConstraintAssessment(
            status="mismatch",
            evidence=non_vacancy,
            reason="Posting explicitly describes a non-active vacancy.",
        )

    if not plan.seniority:
        updates["seniority"] = ConstraintAssessment(
            status="not_applicable",
            evidence="",
            reason="Seniority was not specified.",
        )

    if not plan.work_mode:
        updates["work_mode"] = ConstraintAssessment(
            status="not_applicable",
            evidence="",
            reason="Work mode was not specified.",
        )

    return assessment.model_copy(update=updates)


def deterministic_rejection(
    posting: JobPosting,
    plan: SearchPlan,
) -> RelevanceDecision | None:
    """Reject only strongly supported contradictions."""

    non_vacancy = detect_non_vacancy(posting.description)

    if non_vacancy:
        return RelevanceDecision(
            posting_id=posting.posting_id,
            verdict="irrelevant",
            occupational_verdict="irrelevant",
            reason=f"Not an active vacancy: {non_vacancy}",
            policy_version=POLICY_VERSION,
        )

    training_signal = detect_ai_training_role(posting.title)

    requested_role = plan.primary_title.casefold()

    engineering_request = any(
        term in requested_role
        for term in (
            "software engineer",
            "software developer",
            "backend engineer",
            "backend developer",
            "frontend engineer",
            "frontend developer",
            "full stack developer",
            "full-stack developer",
            "programmer",
        )
    )

    training_request = any(
        term in requested_role
        for term in (
            "trainer",
            "training",
            "annotator",
            "evaluator",
        )
    )

    if training_signal and engineering_request and not training_request:
        return RelevanceDecision(
            posting_id=posting.posting_id,
            verdict="irrelevant",
            occupational_verdict="irrelevant",
            reason=(
                f"Advertised occupation is AI training or evaluation: {training_signal}"
            ),
            policy_version=POLICY_VERSION,
        )

    return None


def validate_batch(
    result: PostingAssessmentBatch,
    postings: list[JobPosting],
    plan: SearchPlan,
) -> None:
    if not isinstance(result, PostingAssessmentBatch):
        raise TypeError("Unexpected relevance output type.")

    expected_ids = {posting.posting_id for posting in postings}

    returned_ids = [item.posting_id for item in result.assessments]

    if set(returned_ids) != expected_ids or len(returned_ids) != len(expected_ids):
        raise ValueError("Missing, duplicate or unexpected posting IDs.")

    expected_requirements = {
        requirement_key(requirement) for requirement in plan.details
    }

    for assessment in result.assessments:
        returned = [
            requirement_key(item.requirement) for item in assessment.requirements
        ]

        if set(returned) != expected_requirements or len(returned) != len(
            expected_requirements
        ):
            raise ValueError("Invalid additional requirement assessments.")


def retry_delay(
    exc: Exception,
    attempt: int,
) -> float:
    """Calculate retry delay without shortening provider cooldowns."""

    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", {})

    delay = parse_retry_after(headers.get("retry-after"))

    if delay is not None:
        return delay

    return min(30.0, 2.0**attempt)


def unresolved_batch(
    postings: list[JobPosting],
    reason: str,
    execution_status: str = "pending",
) -> list[RelevanceDecision]:
    """Represent incomplete inference without fabricating evidence."""

    if execution_status not in {"pending", "failed"}:
        raise ValueError("Invalid unresolved execution status.")

    decisions = []

    for posting in postings:
        decision = uncertain_decision(
            posting,
            reason,
        )

        data = decision.model_dump()
        data["execution_status"] = execution_status

        decisions.append(RelevanceDecision.model_validate(data))

    return decisions


def build_relevance_messages(
    postings: list[JobPosting],
    plan: SearchPlan,
) -> list:
    """Construct the structured relevance request."""

    payload = {
        "search_plan": plan.model_dump(mode="json"),
        "postings": [build_posting_payload(posting) for posting in postings],
    }

    return [
        SystemMessage(content=RELEVANCE_PROMPT),
        HumanMessage(
            content=json.dumps(
                payload,
                ensure_ascii=False,
            )
        ),
    ]


def evaluate_batch(
    postings: list[JobPosting],
    plan: SearchPlan,
    llm: BaseChatModel,
    budget: InferenceBudget | None = None,
    max_attempts: int = 2,
    controller: InferenceController | None = None,
) -> list[RelevanceDecision]:
    """Evaluate a batch with rate-aware, bounded recovery."""

    if not postings:
        return []

    if max_attempts < 1:
        raise ValueError("max_attempts must be positive.")

    settings = get_settings()

    if budget is None:
        budget = InferenceBudget(max_calls=settings.relevance_max_model_calls)

    if controller is None:
        controller = InferenceController(settings)

    if not budget.available:
        return unresolved_batch(
            postings,
            budget.halted_reason or "Relevance inference budget exhausted.",
            execution_status="pending",
        )

    messages = build_relevance_messages(
        postings,
        plan,
    )

    attempted = False
    split_required = False
    failure_reason = "Relevance assessment could not be validated."

    # Creating the structured model does not consume
    # a provider invocation.
    try:
        structured_model = llm.with_structured_output(
            PostingAssessmentBatch,
            method="json_schema",
        )

    except Exception as exc:
        budget.halt("Structured relevance model initialization failed.")

        logger.error(
            "Structured model initialization failed: %s",
            type(exc).__name__,
        )

        return unresolved_batch(
            postings,
            budget.halted_reason,
            execution_status="pending",
        )

    for attempt in range(max_attempts):
        if not budget.available:
            break

        # ---------------------------------------------
        # 1. Reserve local inference capacity
        # ---------------------------------------------

        try:
            controller.acquire(messages)

        except TokenReservationExceeded:
            split_required = True

            failure_reason = (
                "Relevance request exceeded the local token reservation limit."
            )

            break

        except InferenceWaitExceeded:
            budget.halt(
                "Required inference cooldown exceeds the configured wait allowance."
            )

            return unresolved_batch(
                postings,
                budget.halted_reason,
                execution_status=("failed" if attempted else "pending"),
            )

        # ---------------------------------------------
        # 2. Consume the invocation budget only when
        #    a provider request is about to execute.
        # ---------------------------------------------

        budget.consume()
        attempted = True

        try:
            result = structured_model.invoke(messages)

        except (
            AuthenticationError,
            PermissionDeniedError,
        ):
            controller.register_failure()

            budget.halt("Relevance provider authentication or permission failure.")

            return unresolved_batch(
                postings,
                budget.halted_reason,
                execution_status="failed",
            )

        except RateLimitError as exc:
            controller.register_failure()

            controller.register_rate_limit(
                exc,
                attempt=attempt,
            )

            if attempt + 1 < max_attempts and budget.available:
                # The next admission attempt enforces
                # the registered provider cooldown.
                continue

            budget.halt(
                "Relevance provider rate limit persisted after bounded retries."
            )

            return unresolved_batch(
                postings,
                budget.halted_reason,
                execution_status="failed",
            )

        except (
            APIConnectionError,
            APITimeoutError,
        ) as exc:
            controller.register_failure()

            controller.limiter.defer(retry_delay(exc, attempt))

            if attempt + 1 < max_attempts and budget.available:
                continue

            budget.halt(
                "Relevance provider remained unreachable after bounded retries."
            )

            return unresolved_batch(
                postings,
                budget.halted_reason,
                execution_status="failed",
            )

        except APIStatusError as exc:
            controller.register_failure()

            status = exc.status_code

            if status >= 500:
                controller.limiter.defer(retry_delay(exc, attempt))

                if attempt + 1 < max_attempts and budget.available:
                    continue

                budget.halt("Relevance provider server failure.")

                return unresolved_batch(
                    postings,
                    budget.halted_reason,
                    execution_status="failed",
                )

            if status in {400, 413, 422}:
                split_required = True

                failure_reason = (
                    f"Structured relevance request rejected: HTTP {status}."
                )

                break

            budget.halt(f"Relevance provider rejected the request: HTTP {status}.")

            return unresolved_batch(
                postings,
                budget.halted_reason,
                execution_status="failed",
            )

        except Exception as exc:
            controller.register_failure()

            split_required = True

            failure_reason = (
                f"Structured relevance invocation failed: {type(exc).__name__}."
            )

            logger.warning(
                "%s",
                failure_reason,
            )

            continue

        # ---------------------------------------------
        # 3. Validate structured output and evidence
        # ---------------------------------------------

        try:
            validate_batch(
                result,
                postings,
                plan,
            )

            assessments = {item.posting_id: item for item in result.assessments}

            decisions = []

            for posting in postings:
                assessment = apply_deterministic_checks(
                    assessments[posting.posting_id],
                    posting,
                    plan,
                )

                decision = resolve_assessment(
                    assessment,
                    plan,
                )

                decisions.append(
                    decision.model_copy(
                        update={
                            "execution_status": "completed",
                        }
                    )
                )

        except Exception as exc:
            controller.register_failure()

            split_required = True

            failure_reason = (
                f"Relevance output validation failed: {type(exc).__name__}."
            )

            logger.warning(
                "Relevance validation attempt %s/%s failed: %s",
                attempt + 1,
                max_attempts,
                type(exc).__name__,
            )

            continue

        controller.register_success()

        return decisions

    # ---------------------------------------------
    # 4. Recover malformed or oversized batches
    # ---------------------------------------------
    #
    # Provider-wide failures do not trigger recursive
    # splitting. Only request-size or structured-output
    # failures are eligible.
    #
    # All child batches share the same controller
    # and invocation budget.

    if split_required and len(postings) > 1 and budget.available:
        midpoint = len(postings) // 2

        logger.info(
            "Splitting relevance batch | %s -> %s + %s",
            len(postings),
            midpoint,
            len(postings) - midpoint,
        )

        left = evaluate_batch(
            postings=postings[:midpoint],
            plan=plan,
            llm=llm,
            budget=budget,
            max_attempts=max_attempts,
            controller=controller,
        )

        right = evaluate_batch(
            postings=postings[midpoint:],
            plan=plan,
            llm=llm,
            budget=budget,
            max_attempts=max_attempts,
            controller=controller,
        )

        return left + right

    return unresolved_batch(
        postings,
        budget.halted_reason or failure_reason,
        execution_status=("failed" if attempted else "pending"),
    )


def evaluate_relevance(
    postings: list[JobPosting],
    plan: SearchPlan,
    llm: BaseChatModel,
    batch_size: int = 3,
    max_batch_characters: int = 8000,
    budget: InferenceBudget | None = None,
    max_attempts: int = 2,
    controller: InferenceController | None = None,
    on_batch_complete: Callable[[list[RelevanceDecision]], None] | None = None,
) -> list[RelevanceDecision]:
    """Classify postings using shared inference controls."""

    settings = get_settings()

    if budget is None:
        budget = InferenceBudget(max_calls=settings.relevance_max_model_calls)

    if controller is None:
        controller = InferenceController(settings)

    decisions: dict[str, RelevanceDecision] = {}
    pending: list[JobPosting] = []

    # ---------------------------------------------
    # 1. Deterministic prefilter
    # ---------------------------------------------

    for posting in postings:
        rejection = deterministic_rejection(
            posting,
            plan,
        )

        if rejection is not None:
            decisions[posting.posting_id] = rejection.model_copy(
                update={
                    "execution_status": "completed",
                }
            )

        else:
            pending.append(posting)

    logger.info(
        "Deterministic prefilter rejected %s/%s postings",
        len(decisions),
        len(postings),
    )

    if decisions and on_batch_complete is not None:
        on_batch_complete(list(decisions.values()))

    # ---------------------------------------------
    # 2. Construct payload-aware batches
    # ---------------------------------------------

    batches = list(
        build_batches(
            items=pending,
            serializer=build_posting_payload,
            max_items=batch_size,
            max_characters=max_batch_characters,
        )
    )

    # ---------------------------------------------
    # 3. Execute bounded relevance inference
    # ---------------------------------------------

    for index, batch in enumerate(
        batches,
        start=1,
    ):
        logger.info(
            "Relevance batch %s/%s | size=%s | calls=%s/%s",
            index,
            len(batches),
            len(batch),
            budget.used_calls,
            budget.max_calls,
        )

        if budget.available:
            results = evaluate_batch(
                postings=batch,
                plan=plan,
                llm=llm,
                budget=budget,
                max_attempts=max_attempts,
                controller=controller,
            )

        else:
            results = unresolved_batch(
                batch,
                budget.halted_reason or "Inference budget exhausted.",
                execution_status="pending",
            )

        decisions.update({decision.posting_id: decision for decision in results})

        # Optional persistence callback used by the
        # resumable replay pipeline.
        if on_batch_complete is not None:
            on_batch_complete(results)

    ordered = [decisions[posting.posting_id] for posting in postings]

    logger.info(
        "Relevance execution complete | completed=%s | failed=%s | pending=%s",
        sum(item.execution_status == "completed" for item in ordered),
        sum(item.execution_status == "failed" for item in ordered),
        sum(item.execution_status == "pending" for item in ordered),
    )

    return ordered
