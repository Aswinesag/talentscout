import json
import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from talent_scout.processing.posting_signals import (
    detect_ai_training_role,
    detect_non_vacancy,
    infer_work_mode,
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

MAX_DESCRIPTION_CHARACTERS = 4000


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


def evaluate_batch(
    postings: list[JobPosting],
    plan: SearchPlan,
    llm: BaseChatModel,
) -> list[RelevanceDecision]:
    if not postings:
        return []

    payload = {
        "search_plan": plan.model_dump(mode="json"),
        "postings": [build_posting_payload(posting) for posting in postings],
    }

    messages = [
        SystemMessage(content=RELEVANCE_PROMPT),
        HumanMessage(
            content=json.dumps(
                payload,
                ensure_ascii=False,
            )
        ),
    ]

    structured_model = llm.with_structured_output(
        PostingAssessmentBatch,
        method="json_schema",
    )

    for attempt in range(2):
        try:
            result = structured_model.invoke(messages)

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

                decisions.append(
                    resolve_assessment(
                        assessment,
                        plan,
                    )
                )

            return decisions

        except Exception as exc:
            logger.warning(
                "Relevance batch attempt %s failed: %s",
                attempt + 1,
                type(exc).__name__,
            )

    # Recover smaller batches when a larger batch fails.
    if len(postings) > 1:
        midpoint = len(postings) // 2

        return evaluate_batch(
            postings[:midpoint],
            plan,
            llm,
        ) + evaluate_batch(
            postings[midpoint:],
            plan,
            llm,
        )

    return [
        uncertain_decision(
            postings[0],
            "Relevance could not be verified after retries.",
        )
    ]


def evaluate_relevance(
    postings: list[JobPosting],
    plan: SearchPlan,
    llm: BaseChatModel,
    batch_size: int = 5,
) -> list[RelevanceDecision]:
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")

    decisions: dict[str, RelevanceDecision] = {}
    pending: list[JobPosting] = []

    for posting in postings:
        rejection = deterministic_rejection(
            posting,
            plan,
        )

        if rejection is not None:
            decisions[posting.posting_id] = rejection
        else:
            pending.append(posting)

    logger.info(
        "Deterministic prefilter rejected %s/%s postings",
        len(decisions),
        len(postings),
    )

    for start in range(
        0,
        len(pending),
        batch_size,
    ):
        batch = pending[start : start + batch_size]

        logger.info(
            "Semantic assessment: %s-%s of %s",
            start + 1,
            start + len(batch),
            len(pending),
        )

        results = evaluate_batch(
            postings=batch,
            plan=plan,
            llm=llm,
        )

        decisions.update({decision.posting_id: decision for decision in results})

    return [decisions[posting.posting_id] for posting in postings]
