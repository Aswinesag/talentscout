import logging
from collections.abc import Callable

from langchain_core.language_models.chat_models import (
    BaseChatModel,
)
from langgraph.graph import END, START, StateGraph

from talent_scout.config import Settings, get_settings
from talent_scout.graph.checkpoint import create_checkpointer
from talent_scout.graph.nodes.clarification import (
    clarify,
    unresolved,
)
from talent_scout.graph.nodes.intake import assess_request
from talent_scout.graph.nodes.planning import plan_search
from talent_scout.graph.routing import (
    after_assessment,
    after_clarification,
)
from talent_scout.graph.state import ScoutState
from talent_scout.providers.llm import create_llm

logger = logging.getLogger(__name__)


def guarded_execution(
    operation: Callable[[ScoutState], dict],
    state: ScoutState,
    node_name: str,
) -> dict:
    """Handle model and validation failures safely.

    This wrapper must only be used for nodes that
    do not contain LangGraph interrupt calls.
    """

    try:
        return operation(state)

    except Exception as exc:
        error_type = type(exc).__name__

        # Do not log raw provider errors because they
        # may contain sensitive request information.

        logger.error(
            "Node '%s' failed: %s",
            node_name,
            error_type,
        )

        return {
            "status": "failed",
            "errors": [
                f"{node_name}: {error_type}. "
                "Model or validation operation failed. "
                "Retry the run."
            ],
        }


def build_graph(
    settings: Settings | None = None,
    llm: BaseChatModel | None = None,
    checkpointer=None,
):
    """Construct and compile the TalentScout Phase 1 graph."""

    settings = settings if settings is not None else get_settings()

    llm = llm if llm is not None else create_llm(settings)

    saver = checkpointer if checkpointer is not None else create_checkpointer()

    workflow = StateGraph(ScoutState)

    # Node definitions

    def assessment_node(state: ScoutState) -> dict:
        return guarded_execution(
            operation=lambda current_state: assess_request(
                current_state,
                llm,
            ),
            state=state,
            node_name="assess",
        )

    def planning_node(state: ScoutState) -> dict:
        return guarded_execution(
            operation=lambda current_state: plan_search(
                current_state,
                llm,
                settings,
            ),
            state=state,
            node_name="plan",
        )

    def assessment_router(state: ScoutState):
        return after_assessment(
            state,
            settings.max_clarification_rounds,
        )

    # Register graph nodes

    workflow.add_node(
        "assess",
        assessment_node,
    )

    workflow.add_node(
        "clarify",
        clarify,
    )

    workflow.add_node(
        "unresolved",
        unresolved,
    )

    workflow.add_node(
        "plan",
        planning_node,
    )

    # Entry point

    workflow.add_edge(
        START,
        "assess",
    )

    # Conditional ambiguity routing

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

    # Human response routing

    workflow.add_conditional_edges(
        "clarify",
        after_clarification,
        {
            "assess": "assess",
            "end": END,
        },
    )

    # Terminal nodes

    workflow.add_edge(
        "unresolved",
        END,
    )

    workflow.add_edge(
        "plan",
        END,
    )

    return workflow.compile(checkpointer=saver)
