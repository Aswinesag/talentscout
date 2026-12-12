import json
import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from talent_scout.config import Settings, get_settings
from talent_scout.graph.state import ScoutState
from talent_scout.processing.assessment_cache import (
    assessment_statistics,
    load_completed_assessments,
)
from talent_scout.processing.cohorts import build_cohorts
from talent_scout.processing.inference_budget import (
    InferenceBudget,
)
from talent_scout.processing.inference_controller import (
    InferenceController,
)
from talent_scout.processing.query_scheduler import (
    build_query_candidates,
    executed_query_keys,
)
from talent_scout.processing.relevance import (
    evaluate_relevance,
)
from talent_scout.prompts.retrieval import RETRIEVAL_PROMPT
from talent_scout.providers.adzuna import AdzunaClient
from talent_scout.schemas.posting import JobPosting
from talent_scout.tools.jobs_search import (
    RetrievalSession,
    create_search_tool,
)

logger = logging.getLogger(__name__)


def initialize_retrieval(
    state: ScoutState,
) -> dict:
    """Initialize retrieval and inference accounting."""

    plan = state["search_plan"]

    return {
        "search_retry_count": 0,
        "active_lookback_days": plan.lookback_days,
        "tool_calls_used": 0,
        "retrieval_fatal_error": None,
        "retrieval_warnings": [],
        "raw_postings": [],
        "relevant_postings": [],
        "occupational_postings": [],
        "relevance_decisions": [],
        "search_attempts": [],
        "duplicates_removed": 0,
        "postings_dropped_due_to_cap": 0,
        "retrieval_statistics": {},
        "cohort_statistics": {},
        "relevance_model_calls": 0,
        "relevance_halted_reason": None,
        "relevance_inference_statistics": {},
        "status": "retrieving",
    }


def retrieve_jobs(
    state: ScoutState,
    llm: BaseChatModel,
    settings: Settings,
) -> dict:
    """Retrieve real postings using bounded model-driven tools."""

    plan = state["search_plan"]

    attempt = state.get(
        "search_retry_count",
        0,
    )

    existing_postings = [
        JobPosting.model_validate(record)
        for record in state.get(
            "raw_postings",
            [],
        )
    ]

    warnings = list(
        state.get(
            "retrieval_warnings",
            [],
        )
    )

    previous_calls = state.get(
        "tool_calls_used",
        0,
    )

    previous_attempts = list(
        state.get(
            "search_attempts",
            [],
        )
    )

    remaining_total = max(
        0,
        settings.search_max_tool_calls - previous_calls,
    )

    # Reserve part of the global search budget for
    # subsequent broadening attempts.
    if attempt >= settings.search_max_retries:
        attempt_budget = remaining_total

    elif attempt == 0:
        attempt_budget = max(
            1,
            settings.search_max_tool_calls // 2,
        )

    elif attempt == 1:
        attempt_budget = max(
            1,
            settings.search_max_tool_calls // 3,
        )

    else:
        attempt_budget = remaining_total

    attempt_budget = min(
        attempt_budget,
        remaining_total,
    )

    if attempt_budget <= 0:
        warnings.append("Total retrieval tool-call budget exhausted.")

        return {
            "retrieval_warnings": list(dict.fromkeys(warnings)),
            "status": "filtering",
        }

    logger.info(
        "Retrieval attempt %s | lookback=%s days | "
        "tool budget=%s | previous unique postings=%s",
        attempt,
        state["active_lookback_days"],
        attempt_budget,
        len(existing_postings),
    )

    with AdzunaClient(settings) as client:
        session = RetrievalSession(
            plan=plan,
            client=client,
            attempt=attempt,
            lookback_days=state["active_lookback_days"],
            max_tool_calls=attempt_budget,
            max_postings=settings.search_max_postings,
            postings=existing_postings,
            previous_attempts=previous_attempts,
            executed_queries=executed_query_keys(previous_attempts),
        )

        search_tool = create_search_tool(session)

        agent = llm.bind_tools([search_tool])

        # The raw collection target is intentionally larger
        # than the minimum required exact-match cohort.
        collection_target = min(
            settings.search_max_postings,
            len(existing_postings)
            + max(
                plan.target_postings,
                plan.minimum_postings * 3,
            ),
        )

        max_model_turns = attempt_budget + 3

        consecutive_invalid_turns = 0

        for _ in range(max_model_turns):
            if (
                session.remaining_calls <= 0
                or session.fatal_error
                or len(session.postings) >= settings.search_max_postings
            ):
                break

            history = previous_attempts + [
                record.model_dump(mode="json") for record in session.attempts
            ]

            candidates = build_query_candidates(
                plan=plan,
                history=history,
                lookback_days=session.lookback_days,
            )

            if not candidates:
                logger.info("No additional eligible search queries.")

                break

            unused_titles = [
                candidate for candidate in candidates if candidate.priority == 0
            ]

            if len(session.postings) >= collection_target and not unused_titles:
                logger.info("Raw collection target reached.")

                break

            context = {
                "search_plan": plan.model_dump(mode="json"),
                "active_lookback_days": (session.lookback_days),
                "attempt": attempt,
                "remaining_tool_calls": (session.remaining_calls),
                "unique_postings": len(session.postings),
                "collection_target": (collection_target),
                "available_queries": [candidate.as_dict() for candidate in candidates],
                "search_history": history,
                "instruction": (
                    "Select one available query and execute search_jobs now."
                ),
            }

            # Use compact fresh context instead of retaining
            # an increasingly large tool-call transcript.
            messages = [
                SystemMessage(content=RETRIEVAL_PROMPT),
                HumanMessage(
                    content=json.dumps(
                        context,
                        ensure_ascii=False,
                    )
                ),
            ]

            try:
                response = agent.invoke(messages)

            except Exception as exc:
                warnings.append(f"Retrieval model failed: {type(exc).__name__}.")

                logger.warning(
                    "Retrieval model failed: %s",
                    type(exc).__name__,
                )

                break

            if not isinstance(
                response,
                AIMessage,
            ):
                warnings.append("Unexpected retrieval model response.")

                break

            if not response.tool_calls:
                consecutive_invalid_turns += 1

                logger.warning(
                    "Retrieval model returned no tool calls "
                    "despite available search candidates."
                )

                if consecutive_invalid_turns >= 2:
                    warnings.append(
                        "Retrieval model repeatedly stopped "
                        "despite available search queries."
                    )

                    break

                continue

            before_attempts = len(session.attempts)

            for call in response.tool_calls:
                if (
                    session.remaining_calls <= 0
                    or session.fatal_error
                    or len(session.postings) >= settings.search_max_postings
                ):
                    break

                if call.get("name") != search_tool.name:
                    session.tool_calls += 1

                    logger.warning("Rejected unknown retrieval tool.")

                    continue

                before_calls = session.tool_calls

                try:
                    output = search_tool.invoke(call.get("args", {}))

                    result = json.loads(output)

                    logger.info(
                        "Search tool | status=%s | title=%s | page=%s | new=%s",
                        result.get("status"),
                        result.get("title"),
                        result.get("page"),
                        result.get("new_unique_count"),
                    )

                except Exception as exc:
                    # Count validation failures even when
                    # execution never entered the tool.
                    if session.tool_calls == before_calls:
                        session.tool_calls += 1

                    warnings.append(
                        f"Search tool execution failed: {type(exc).__name__}."
                    )

                    logger.warning(
                        "Search tool failed: %s",
                        type(exc).__name__,
                    )

            if len(session.attempts) == before_attempts:
                consecutive_invalid_turns += 1

            else:
                consecutive_invalid_turns = 0

            if consecutive_invalid_turns >= 3:
                warnings.append(
                    "Retrieval stopped after repeated invalid tool selections."
                )

                break

        if session.fatal_error:
            warnings.append(session.fatal_error)

        if session.remaining_calls == 0:
            warnings.append(
                f"Search attempt {attempt} exhausted its allocated tool-call budget."
            )

        if session.dropped_due_to_cap:
            warnings.append(
                "Additional unique postings were discarded "
                "because the retention limit was reached."
            )

        logger.info(
            "Retrieval attempt complete | unique=%s | tool calls=%s | duplicates=%s",
            len(session.postings),
            session.tool_calls,
            session.duplicates_removed,
        )

        return {
            "raw_postings": [
                posting.model_dump(mode="json") for posting in session.postings
            ],
            "search_attempts": (
                previous_attempts
                + [record.model_dump(mode="json") for record in session.attempts]
            ),
            "tool_calls_used": (previous_calls + session.tool_calls),
            "duplicates_removed": (
                state.get(
                    "duplicates_removed",
                    0,
                )
                + session.duplicates_removed
            ),
            "postings_dropped_due_to_cap": (
                state.get(
                    "postings_dropped_due_to_cap",
                    0,
                )
                + session.dropped_due_to_cap
            ),
            "retrieval_fatal_error": (session.fatal_error),
            "retrieval_warnings": list(dict.fromkeys(warnings)),
            "status": "filtering",
        }


def filter_relevant_jobs(
    state: ScoutState,
    llm: BaseChatModel,
    settings: Settings | None = None,
    controller: InferenceController | None = None,
) -> dict:
    """Classify postings and preserve completed assessments."""

    settings = settings or get_settings()

    if controller is None:
        controller = InferenceController(settings)

    postings = [
        JobPosting.model_validate(record)
        for record in state.get(
            "raw_postings",
            [],
        )
    ]

    existing_decisions = load_completed_assessments(
        state.get("relevance_decisions", []),
        policy_version="2.1",
    )

    pending = [
        posting for posting in postings if posting.posting_id not in existing_decisions
    ]

    budget = InferenceBudget(
        max_calls=settings.relevance_max_model_calls,
        used_calls=state.get(
            "relevance_model_calls",
            0,
        ),
        halted_reason=state.get(
            "relevance_halted_reason",
        ),
    )

    logger.info(
        "Relevance filtering | total=%s | "
        "completed cache=%s | pending=%s | "
        "remaining model calls=%s",
        len(postings),
        len(postings) - len(pending),
        len(pending),
        budget.remaining_calls,
    )

    if pending:
        decisions = evaluate_relevance(
            postings=pending,
            plan=state["search_plan"],
            llm=llm,
            batch_size=settings.relevance_batch_size,
            max_batch_characters=(settings.relevance_max_batch_characters),
            budget=budget,
            max_attempts=settings.relevance_max_attempts,
            controller=controller,
        )

        existing_decisions.update(
            {decision.posting_id: decision for decision in decisions}
        )

    ordered_decisions = [existing_decisions[posting.posting_id] for posting in postings]

    cohorts = build_cohorts(
        postings,
        ordered_decisions,
    )

    execution_statistics = assessment_statistics(ordered_decisions)

    incomplete = (
        execution_statistics["failed_assessments"]
        + execution_statistics["pending_assessments"]
    )

    warnings = list(state.get("retrieval_warnings", []))

    if budget.halted_reason:
        warnings.append(budget.halted_reason)

    if incomplete:
        warnings.append(
            f"{incomplete} postings have incomplete "
            "relevance assessments. These postings "
            "must not be interpreted as evidence "
            "of absent market demand."
        )

    if budget.remaining_calls == 0 and incomplete:
        warnings.append("Relevance inference budget exhausted.")

    logger.info(
        "Relevance complete | occupational=%s | "
        "exact=%s | completed=%s | failed=%s | pending=%s",
        len(cohorts.occupational),
        len(cohorts.exact),
        execution_statistics["completed_assessments"],
        execution_statistics["failed_assessments"],
        execution_statistics["pending_assessments"],
    )

    return {
        "relevance_decisions": [
            decision.model_dump(mode="json") for decision in ordered_decisions
        ],
        "relevant_postings": [
            posting.model_dump(mode="json") for posting in cohorts.exact
        ],
        "occupational_postings": [
            posting.model_dump(mode="json") for posting in cohorts.occupational
        ],
        "cohort_statistics": {
            **cohorts.statistics(),
            **execution_statistics,
        },
        "relevance_model_calls": budget.used_calls,
        "relevance_halted_reason": budget.halted_reason,
        "relevance_inference_statistics": {
            **budget.as_dict(),
            **controller.statistics(),
            **execution_statistics,
        },
        "retrieval_warnings": list(dict.fromkeys(warnings)),
        "status": "filtering",
    }
