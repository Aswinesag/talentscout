import json
import re

from langchain_core.language_models.chat_models import (
    BaseChatModel,
)
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)

from talent_scout.graph.state import ScoutState
from talent_scout.prompts.intake import INTAKE_PROMPT
from talent_scout.schemas.clarification import IntakeResult
from talent_scout.schemas.request import HiringRequest

VAGUE_VALUES = {
    "",
    "anything",
    "anywhere",
    "whatever",
    "not sure",
    "unknown",
    "unspecified",
    "none",
    "n/a",
}


def is_vague(value: str | None) -> bool:
    """Identify missing or explicitly vague values."""

    if value is None:
        return True

    return value.strip().casefold() in VAGUE_VALUES


def unique_questions(
    questions: list[str],
) -> list[str]:
    """Remove empty and duplicate clarification questions."""

    result: list[str] = []
    seen: set[str] = set()

    for question in questions:
        question = question.strip()

        if not question:
            continue

        normalized = question.casefold().rstrip("?")

        if normalized in seen:
            continue

        seen.add(normalized)
        result.append(question)

    return result[:3]


def question_topic(question: str) -> str | None:
    """Identify common clarification question categories."""

    normalized = question.casefold()

    topics = {
        "role": (
            "job title",
            "job role",
            "engineering role",
            "engineering discipline",
            "specialization",
            "occupation",
            "type of engineer",
            "type of engineering",
        ),
        "country": (
            "which country",
            "what country",
            "country is",
        ),
        "location": (
            "city",
            "location",
            "geographic",
            "statewide",
            "region",
            "search cover",
            "entire state",
        ),
        "currency": (
            "currency",
            "usd",
            "inr",
            "gbp",
        ),
        "seniority": (
            "seniority",
            "experience level",
        ),
        "work_mode": (
            "remote",
            "hybrid",
            "onsite",
            "on-site",
        ),
    }

    for topic, keywords in topics.items():
        if any(keyword in normalized for keyword in keywords):
            return topic

    return None


def merge_questions(
    required: list[str],
    generated: list[str],
) -> list[str]:
    """Prefer specific questions while preserving required topics."""

    selected: list[str] = []
    seen_topics: set[str] = set()

    for fallback in required:
        topic = question_topic(fallback)

        if topic and topic in seen_topics:
            continue

        specific = next(
            (
                question
                for question in generated
                if topic and question_topic(question) == topic
            ),
            fallback,
        )

        selected.append(specific)

        if topic:
            seen_topics.add(topic)

    for question in generated:
        topic = question_topic(question)

        if topic and topic in seen_topics:
            continue

        selected.append(question)

        if topic:
            seen_topics.add(topic)

    return unique_questions(selected)


def assess_request(
    state: ScoutState,
    llm: BaseChatModel,
) -> dict:
    """Extract hiring intent and identify unresolved ambiguity."""

    raw_request = state["raw_request"].strip()

    if not raw_request:
        return {
            "status": "failed",
            "errors": ["A non-empty hiring request is required."],
        }

    # Recovery fast-path: a seeded, previously validated
    # hiring request is reused without a new provider call.
    # Active clarification rounds must re-assess normally, so
    # the fast-path applies only to freshly seeded recovery
    # state with no clarification history.
    existing = state.get("hiring_request")

    history = state.get(
        "clarification_history",
        [],
    )

    if existing is not None and not history and not state.get("clarification_rounds"):
        request = HiringRequest.model_validate(existing)

        return {
            "hiring_request": request,
            "clarification_questions": [],
            "assumptions": list(state.get("assumptions", [])),
            "status": "intake",
            "errors": [],
        }

    payload = {
        "request": raw_request,
        "history": [entry.model_dump(mode="json") for entry in history],
    }

    structured_llm = llm.with_structured_output(
        IntakeResult,
        method="json_schema",
    )

    result = structured_llm.invoke(
        [
            SystemMessage(content=INTAKE_PROMPT),
            HumanMessage(
                content=json.dumps(
                    payload,
                    ensure_ascii=False,
                )
            ),
        ]
    )

    if not isinstance(result, IntakeResult):
        raise TypeError("Expected a validated IntakeResult object.")

    request = result.request

    # Normalize country and currency representations.
    country = request.country_code.strip().lower() if request.country_code else None

    currency = request.currency.strip().upper() if request.currency else None

    request = request.model_copy(
        update={
            "country_code": country,
            "currency": currency,
        }
    )

    questions = [question.strip() for question in result.questions if question.strip()]

    required_questions: list[str] = []

    # Deterministic checks supplement semantic assessment.
    if is_vague(request.role):
        required_questions.append("What specific job title are you hiring for?")

    if is_vague(request.location):
        required_questions.append(
            "Which city, region or country should the search cover?"
        )

    elif not country or not re.fullmatch(r"[a-z]{2}", country):
        required_questions.append("Which country is the requested location in?")

    if currency and not re.fullmatch(
        r"[A-Z]{3}",
        currency,
    ):
        required_questions.append(
            "Which currency should the compensation "
            "analysis use, such as USD, INR or GBP?"
        )

    # Mandatory missing fields take precedence over
    # additional model-generated questions.
    questions = merge_questions(
        required=required_questions,
        generated=questions,
    )

    assumptions = list(
        dict.fromkeys(
            assumption.strip()
            for assumption in result.assumptions
            if assumption.strip()
        )
    )

    return {
        "hiring_request": request,
        "clarification_questions": questions,
        "assumptions": assumptions,
        "status": "intake",
        "errors": [],
    }
