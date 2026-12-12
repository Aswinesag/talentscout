import logging
from collections.abc import Callable

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from talent_scout.config import Settings, get_settings
from talent_scout.graph.checkpoint import (
    create_checkpointer,
)
from talent_scout.graph.nodes.clarification import (
    clarify,
    unresolved,
)
from talent_scout.graph.nodes.coverage import (
    assess_coverage,
    broaden_search,
    finalize_retrieval,
)
from talent_scout.graph.nodes.intake import (
    assess_request,
)
from talent_scout.graph.nodes.planning import (
    plan_search,
)
from talent_scout.graph.nodes.retrieval import (
    filter_relevant_jobs,
    initialize_retrieval,
    retrieve_jobs,
)
from talent_scout.graph.routing import (
    after_assessment,
    after_clarification,
    after_coverage,
)
from talent_scout.graph.state import ScoutState
from talent_scout.providers.llm import create_llm

logger = logging.getLogger(__name__)


def guarded_execution(
    operation: Callable[[ScoutState], dict],
    state: ScoutState,
    node_name: str,
) -> dict:
    try:
        return operation(state)

    except Exception as exc:
        error_type = type(exc).__name__

        logger.error(
            "Node '%s' failed: %s",
            node_name,
            error_type,
        )

        return {
            "status": "failed",
            "errors": state.get("errors", [])
            + [f"{node_name}: {error_type}. Operation failed safely."],
        }


def build_graph(
    settings: Settings | None = None,
    llm: BaseChatModel | None = None,
    checkpointer=None,
    enable_retrieval: bool = False,
):
    settings = settings or get_settings()

    llm = llm if llm is not None else create_llm(settings)

    saver = checkpointer if checkpointer is not None else create_checkpointer()

    workflow = StateGraph(ScoutState)

    def assessment_node(state: ScoutState) -> dict:
        return guarded_execution(
            lambda current: assess_request(
                current,
                llm,
            ),
            state,
            "assess",
        )

    def planning_node(state: ScoutState) -> dict:
        return guarded_execution(
            lambda current: plan_search(
                current,
                llm,
                settings,
            ),
            state,
            "plan",
        )

    def assessment_router(state: ScoutState):
        return after_assessment(
            state,
            settings.max_clarification_rounds,
        )

    workflow.add_node("assess", assessment_node)
    workflow.add_node("clarify", clarify)
    workflow.add_node("unresolved", unresolved)
    workflow.add_node("plan", planning_node)

    workflow.add_edge(START, "assess")

    workflow.add_conditional_edges(
        "assess",
        assessment_router,
        {
            "clarify": "clarify",
            "plan": "plan",
            "unresolved": "unresolved",
            "end": END,
        },
    )

    workflow.add_conditional_edges(
        "clarify",
        after_clarification,
        {
            "assess": "assess",
            "end": END,
        },
    )

    workflow.add_edge("unresolved", END)

    if not enable_retrieval:
        workflow.add_edge("plan", END)

        return workflow.compile(checkpointer=saver)

    def retrieval_node(state: ScoutState) -> dict:
        return guarded_execution(
            lambda current: retrieve_jobs(
                current,
                llm,
                settings,
            ),
            state,
            "retrieve_jobs",
        )

    def relevance_node(state: ScoutState) -> dict:
        return guarded_execution(
            lambda current: filter_relevant_jobs(
                current,
                llm,
            ),
            state,
            "filter_relevance",
        )

    def broadening_node(state: ScoutState) -> dict:
        return guarded_execution(
            lambda current: broaden_search(
                current,
                settings,
            ),
            state,
            "broaden_search",
        )

    def coverage_router(state: ScoutState):
        if state.get("status") == "failed":
            return "end"

        return after_coverage(state, settings)

    def continue_or_end(state: ScoutState):
        return "end" if state.get("status") == "failed" else "continue"

    workflow.add_node(
        "initialize_retrieval",
        initialize_retrieval,
    )

    workflow.add_node(
        "retrieve_jobs",
        retrieval_node,
    )

    workflow.add_node(
        "filter_relevance",
        relevance_node,
    )

    workflow.add_node(
        "assess_coverage",
        assess_coverage,
    )

    workflow.add_node(
        "broaden_search",
        broadening_node,
    )

    workflow.add_node(
        "finalize_retrieval",
        finalize_retrieval,
    )

    workflow.add_conditional_edges(
        "plan",
        continue_or_end,
        {
            "continue": "initialize_retrieval",
            "end": END,
        },
    )

    workflow.add_edge(
        "initialize_retrieval",
        "retrieve_jobs",
    )

    workflow.add_conditional_edges(
        "retrieve_jobs",
        continue_or_end,
        {
            "continue": "filter_relevance",
            "end": END,
        },
    )

    workflow.add_conditional_edges(
        "filter_relevance",
        continue_or_end,
        {
            "continue": "assess_coverage",
            "end": END,
        },
    )

    workflow.add_conditional_edges(
        "assess_coverage",
        coverage_router,
        {
            "broaden": "broaden_search",
            "finalize": "finalize_retrieval",
            "end": END,
        },
    )

    workflow.add_conditional_edges(
        "broaden_search",
        continue_or_end,
        {
            "continue": "retrieve_jobs",
            "end": END,
        },
    )

    workflow.add_edge(
        "finalize_retrieval",
        END,
    )

    return workflow.compile(checkpointer=saver)
