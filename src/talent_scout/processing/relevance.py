import json
import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)

from talent_scout.prompts.relevance import RELEVANCE_PROMPT
from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.retrieval import (
    RelevanceBatch,
    RelevanceDecision,
)
from talent_scout.schemas.search import SearchPlan

logger = logging.getLogger(__name__)


def build_posting_payload(
    posting: JobPosting,
) -> dict:
    return {
        "posting_id": posting.posting_id,
        "title": posting.title,
        "company": posting.company,
        "location": posting.location,
        "country_code": posting.country_code,
        "description": posting.description[:1800],
        "description_truncated": (len(posting.description) > 1800),
        "work_mode": posting.work_mode,
        "contract_type": posting.contract_type,
    }


def uncertain_decision(
    posting: JobPosting,
    reason: str,
) -> RelevanceDecision:
    return RelevanceDecision(
        posting_id=posting.posting_id,
        verdict="uncertain",
        reason=reason,
    )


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

    expected_ids = {posting.posting_id for posting in postings}

    structured_model = llm.with_structured_output(
        RelevanceBatch,
        method="json_schema",
    )

    messages = [
        SystemMessage(content=RELEVANCE_PROMPT),
        HumanMessage(
            content=json.dumps(
                payload,
                ensure_ascii=False,
            )
        ),
    ]

    for attempt in range(2):
        try:
            result = structured_model.invoke(messages)

            if not isinstance(result, RelevanceBatch):
                raise ValueError("Invalid relevance output type.")

            returned_ids = [decision.posting_id for decision in result.decisions]

            if set(returned_ids) != expected_ids or len(returned_ids) != len(
                expected_ids
            ):
                raise ValueError("Missing, duplicate or unexpected posting IDs.")

            decisions_by_id = {
                decision.posting_id: decision for decision in result.decisions
            }

            return [decisions_by_id[posting.posting_id] for posting in postings]

        except Exception as exc:
            logger.warning(
                "Relevance batch attempt %s failed: %s",
                attempt + 1,
                type(exc).__name__,
            )

    return [
        uncertain_decision(
            posting,
            "Relevance could not be verified after retries.",
        )
        for posting in postings
    ]


def evaluate_relevance(
    postings: list[JobPosting],
    plan: SearchPlan,
    llm: BaseChatModel,
    batch_size: int = 10,
) -> list[RelevanceDecision]:
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")

    decisions: list[RelevanceDecision] = []

    for start in range(0, len(postings), batch_size):
        batch = postings[start : start + batch_size]

        logger.info(
            "Evaluating relevance: postings %s-%s of %s",
            start + 1,
            start + len(batch),
            len(postings),
        )

        decisions.extend(
            evaluate_batch(
                postings=batch,
                plan=plan,
                llm=llm,
            )
        )

    return decisions
