import json
import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from talent_scout.config import Settings
from talent_scout.graph.state import ScoutState
from talent_scout.processing.relevance import (
    evaluate_relevance,
)
from talent_scout.prompts.retrieval import RETRIEVAL_PROMPT
from talent_scout.providers.adzuna import AdzunaClient
from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.retrieval import (
    RelevanceDecision,
)
from talent_scout.tools.jobs_search import (
    RetrievalSession,
    create_search_tool,
)

logger = logging.getLogger(__name__)


def initialize_retrieval(
    state: ScoutState,
) -> dict:
    plan = state["search_plan"]

    return {
        "search_retry_count": 0,
        "active_lookback_days": plan.lookback_days,
        "tool_calls_used": 0,
        "retrieval_fatal_error": None,
        "retrieval_warnings": [],
        "raw_postings": [],
        "relevant_postings": [],
        "relevance_decisions": [],
        "search_attempts": [],
        "duplicates_removed": 0,
        "postings_dropped_due_to_cap": 0,
        "retrieval_statistics": {},
        "status": "retrieving",
    }


def retrieve_jobs(
    state: ScoutState,
    llm: BaseChatModel,
    settings: Settings,
) -> dict:
    plan = state["search_plan"]

    attempt = state.get(
        "search_retry_count",
        0,
    )

    existing_postings = [
        JobPosting.model_validate(record) for record in state.get("raw_postings", [])
    ]

    warnings = list(state.get("retrieval_warnings", []))

    previous_calls = state.get("tool_calls_used", 0)

    remaining_total = max(
        0,
        settings.search_max_tool_calls - previous_calls,
    )

    # Reserve a portion of the total budget for
    # subsequent broadening attempts.
    if attempt == 0:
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
            "retrieval_warnings": warnings,
            "status": "filtering",
        }

    logger.info(
        "Retrieval attempt %s | lookback=%s days | tool budget=%s",
        attempt,
        state["active_lookback_days"],
        attempt_budget,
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
        )

        search_tool = create_search_tool(session)

        agent = llm.bind_tools([search_tool])

        collection_target = min(
            settings.search_max_postings,
            max(
                plan.target_postings,
                len(existing_postings) + plan.minimum_postings,
            ),
        )

        context = {
            "search_plan": plan.model_dump(mode="json"),
            "active_lookback_days": (session.lookback_days),
            "attempt": attempt,
            "remaining_tool_calls": attempt_budget,
            "existing_unique_postings": (len(existing_postings)),
            "collection_target": collection_target,
        }

        messages = [
            SystemMessage(content=RETRIEVAL_PROMPT),
            HumanMessage(
                content=json.dumps(
                    context,
                    ensure_ascii=False,
                )
            ),
        ]

        # Bound both model turns and tool calls.
        max_model_turns = attempt_budget + 3

        for _ in range(max_model_turns):
            if (
                session.remaining_calls <= 0
                or session.fatal_error
                or len(session.postings) >= collection_target
            ):
                break

            try:
                response = agent.invoke(messages)

            except Exception as exc:
                warnings.append(f"Retrieval model failed: {type(exc).__name__}.")
                break

            if not isinstance(response, AIMessage):
                warnings.append("Unexpected retrieval model response.")
                break

            messages.append(response)

            if not response.tool_calls:
                if session.tool_calls == 0:
                    warnings.append(
                        "Retrieval model stopped without executing a search tool."
                    )

                break

            for call in response.tool_calls:
                call_id = call.get("id")

                if not call_id:
                    warnings.append("Model returned a tool call without an identifier.")
                    continue

                if (
                    session.remaining_calls <= 0
                    or session.fatal_error
                    or len(session.postings) >= collection_target
                ):
                    output = json.dumps(
                        {
                            "status": "stopped",
                            "reason": ("Execution limit reached."),
                        }
                    )

                elif call.get("name") != search_tool.name:
                    session.tool_calls += 1

                    output = json.dumps(
                        {
                            "status": "rejected",
                            "reason": "Unknown tool.",
                        }
                    )

                else:
                    before = session.tool_calls

                    try:
                        output = search_tool.invoke(call.get("args", {}))

                    except Exception as exc:
                        if session.tool_calls == before:
                            session.tool_calls += 1

                        output = json.dumps(
                            {
                                "status": "failed",
                                "error": (type(exc).__name__),
                            }
                        )

                        warnings.append(
                            "A search tool call failed validation or execution."
                        )

                messages.append(
                    ToolMessage(
                        content=str(output),
                        tool_call_id=call_id,
                        name=call.get(
                            "name",
                            search_tool.name,
                        ),
                    )
                )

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

        return {
            "raw_postings": [
                posting.model_dump(mode="json") for posting in session.postings
            ],
            "search_attempts": (
                state.get("search_attempts", [])
                + [record.model_dump(mode="json") for record in session.attempts]
            ),
            "tool_calls_used": (previous_calls + session.tool_calls),
            "duplicates_removed": (
                state.get("duplicates_removed", 0) + session.duplicates_removed
            ),
            "postings_dropped_due_to_cap": (
                state.get(
                    "postings_dropped_due_to_cap",
                    0,
                )
                + session.dropped_due_to_cap
            ),
            "retrieval_fatal_error": (session.fatal_error),
            "retrieval_warnings": warnings,
            "status": "filtering",
        }


def filter_relevant_jobs(
    state: ScoutState,
    llm: BaseChatModel,
) -> dict:
    postings = [
        JobPosting.model_validate(record) for record in state.get("raw_postings", [])
    ]

    existing_decisions = {
        record["posting_id"]: (RelevanceDecision.model_validate(record))
        for record in state.get(
            "relevance_decisions",
            [],
        )
    }

    pending = [
        posting for posting in postings if posting.posting_id not in existing_decisions
    ]

    if pending:
        decisions = evaluate_relevance(
            postings=pending,
            plan=state["search_plan"],
            llm=llm,
            batch_size=10,
        )

        existing_decisions.update(
            {decision.posting_id: decision for decision in decisions}
        )

    relevant = [
        posting
        for posting in postings
        if (
            posting.posting_id in existing_decisions
            and existing_decisions[posting.posting_id].verdict == "relevant"
        )
    ]

    logger.info(
        "Relevance filtering complete: %s/%s relevant",
        len(relevant),
        len(postings),
    )

    return {
        "relevance_decisions": [
            decision.model_dump(mode="json") for decision in existing_decisions.values()
        ],
        "relevant_postings": [posting.model_dump(mode="json") for posting in relevant],
        "status": "filtering",
    }
