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

from talent_scout.config import get_settings
from talent_scout.processing.failure_policy import (
    FailureAction,
    classify_failure,
)
from talent_scout.processing.inference_batches import (
    build_inference_batches,
)
from talent_scout.processing.inference_budget import (
    InferenceBudget,
    InferenceBudgetExhausted,
)
from talent_scout.processing.inference_controller import (
    InferenceController,
)
from talent_scout.processing.inference_policy import (
    InferenceTask,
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
from talent_scout.processing.semantic_failures import (
    PostingIdentityMismatchError,
    RequirementCoverageError,
)
from talent_scout.processing.structured_inference import (
    parse_structured_response,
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
        raise PostingIdentityMismatchError(
            "Missing, duplicate or unexpected posting IDs."
        )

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
            raise RequirementCoverageError(
                "Invalid additional requirement assessments."
            )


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
    # a provider invocation. Raw responses are captured
    # so provider usage is recorded even when structured
    # parsing subsequently fails.
    try:
        structured_model = llm.with_structured_output(
            PostingAssessmentBatch,
            method="json_schema",
            include_raw=True,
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
        # 1. Reserve local inference capacity with
        #    task-specific estimation.
        # ---------------------------------------------

        try:
            reservation = controller.acquire(
                messages,
                task=InferenceTask.RELEVANCE,
                posting_count=len(postings),
            )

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
        #    Durable reservations are persisted before
        #    the local counter advances.
        # ---------------------------------------------

        try:
            budget.consume()

        except InferenceBudgetExhausted:
            break

        except RuntimeError as exc:
            budget.halt(
                f"Persistent inference reservation failed: {type(exc).__name__}."
            )

            return unresolved_batch(
                postings,
                budget.halted_reason,
                execution_status=("failed" if attempted else "pending"),
            )

        attempted = True

        invocation_started = time.perf_counter()

        controller.register_invocation(
            len(postings),
            task=InferenceTask.RELEVANCE,
            is_retry=(attempt > 0),
        )

        try:
            response = structured_model.invoke(messages)

            result = parse_structured_response(
                response,
                PostingAssessmentBatch,
                controller=controller,
                reservation=reservation,
            )

            controller.register_invocation_duration(
                time.perf_counter() - invocation_started,
                task=InferenceTask.RELEVANCE,
            )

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

            # Semantic validation and deterministic resolution
            # both succeeded: the request is eligible for
            # buffered reconciliation (no-op under the
            # conservative default).
            controller.authorize_reconciliation(reservation)

        except Exception as exc:
            controller.reject_reconciliation(reservation)

            failure = classify_failure(
                exc,
                batch_size=len(postings),
                attempt=attempt,
                max_attempts=max_attempts,
            )

            controller.register_failure(task=InferenceTask.RELEVANCE)

            if isinstance(exc, RateLimitError):
                controller.register_rate_limit(
                    exc,
                    attempt=attempt,
                    task=InferenceTask.RELEVANCE,
                )

            elif isinstance(
                exc,
                (APITimeoutError, APIConnectionError, APIStatusError),
            ):
                controller.limiter.defer(retry_delay(exc, attempt))

            if failure.reason == "unexpected_internal_failure":
                # Unexpected internal failures are logged with
                # their central classification, are never
                # disguised as provider failures, and receive
                # only the bounded attempts of this loop.
                split_required = True

                failure_reason = f"Unexpected internal failure: {type(exc).__name__}."

                logger.warning("%s", failure_reason)

                continue

            if failure.action is FailureAction.HALT and failure.reason not in {
                "request_token_budget_exceeded",
                "provider_request_rejected",
                "structured_response_attempts_exhausted",
            }:
                # Provider-wide failures halt the remaining
                # pipeline. Record-scoped size and validation
                # failures only fail this batch.
                budget.halt(f"Relevance inference halted: {failure.reason}.")

                return unresolved_batch(
                    postings,
                    budget.halted_reason,
                    execution_status="failed",
                )

            if failure.action in {FailureAction.RETRY, FailureAction.REPAIR} and (
                budget.available
            ):
                continue

            split_required = True

            failure_reason = f"Relevance batch failed: {failure.reason}."

            break

        controller.register_success(task=InferenceTask.RELEVANCE)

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
    durable_store=None,
) -> list[RelevanceDecision]:
    """Classify postings using shared inference controls.

    Batches are planned adaptively from task-specific token
    estimates. Per-posting payload truncation bounds the
    serialized character size of each record, so the
    configured character allowance remains respected through
    the token estimator. Oversized individual postings are
    represented as explicit unresolved assessments; no input
    posting is dropped.
    """

    settings = get_settings()

    if budget is None:
        budget = InferenceBudget(max_calls=settings.relevance_max_model_calls)

    if controller is None:
        controller = InferenceController(settings)

    identifiers = [posting.posting_id for posting in postings]

    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate posting identifiers in relevance input.")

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
    # 2. Plan adaptive task-aware batches
    # ---------------------------------------------

    planned_batches = list(
        build_inference_batches(
            pending,
            lambda batch: build_relevance_messages(
                batch,
                plan,
            ),
            controller,
            task=InferenceTask.RELEVANCE,
            max_items=batch_size,
        )
    )

    oversized_count = sum(1 for batch in planned_batches if batch.oversized)

    if oversized_count:
        controller.register_oversized(oversized_count)

    controller.register_planned_batches(
        len(planned_batches),
        task=InferenceTask.RELEVANCE,
    )

    logger.info(
        "Relevance batching planned | batches=%s | sizes=%s | oversized=%s",
        len(planned_batches),
        [len(batch.items) for batch in planned_batches],
        oversized_count,
    )

    stage_started = time.perf_counter()

    # ---------------------------------------------
    # 3. Execute bounded relevance inference
    # ---------------------------------------------

    for index, planned in enumerate(
        planned_batches,
        start=1,
    ):
        batch = list(planned.items)

        logger.info(
            "Relevance batch %s/%s | size=%s | estimated_tokens=%s | calls=%s/%s",
            index,
            len(planned_batches),
            len(batch),
            planned.estimated_tokens,
            budget.used_calls,
            budget.max_calls,
        )

        if planned.oversized:
            results = unresolved_batch(
                batch,
                "Relevance request exceeded the configured token allowance.",
                execution_status="pending",
            )

        elif budget.available:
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

        # Persist verified completed assessments immediately
        # so interrupted executions resume without
        # re-invoking the provider for completed records.
        if durable_store is not None:
            completed = [
                decision
                for decision in results
                if decision.execution_status == "completed"
            ]

            if completed:
                durable_store.update(completed)

        # Optional persistence callback used by the
        # resumable replay pipeline.
        if on_batch_complete is not None:
            on_batch_complete(results)

    ordered = [decisions[posting.posting_id] for posting in postings]

    controller.register_stage_duration(
        time.perf_counter() - stage_started,
        task=InferenceTask.RELEVANCE,
    )

    logger.info(
        "Relevance execution complete | completed=%s | failed=%s | pending=%s",
        sum(item.execution_status == "completed" for item in ordered),
        sum(item.execution_status == "failed" for item in ordered),
        sum(item.execution_status == "pending" for item in ordered),
    )

    return ordered
