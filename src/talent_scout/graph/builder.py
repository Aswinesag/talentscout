import logging
import time
from collections.abc import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from talent_scout.config import Settings, get_settings
from talent_scout.graph.checkpoint import (
    create_checkpointer,
)
from talent_scout.graph.nodes.analytics import (
    analyze_market_node,
    extract_skills_node,
    finalize_intelligence_node,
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
from talent_scout.graph.nodes.reporting import generate_brief_node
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
from talent_scout.processing.inference_controller import (
    ModelControllerRegistry,
)
from talent_scout.providers.llm import (
    create_llm,
    create_relevance_llm,
    create_skill_llm,
    create_synthesis_llm,
)

logger = logging.getLogger(__name__)


def guarded_execution(
    operation: Callable[[ScoutState], dict],
    state: ScoutState,
    node_name: str,
) -> dict:
    """Execute a non-interrupting graph node safely.

    Preserve previous errors and avoid exposing raw
    provider exceptions or credentials.
    """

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
            "errors": (
                state.get(
                    "errors",
                    [],
                )
                + [f"{node_name}: {error_type}. Operation failed safely."]
            ),
        }


def timed_execution(
    operation: Callable[[ScoutState], dict],
    state: ScoutState,
    node_name: str,
    stage_name: str,
) -> dict:
    """Execute a node and record its monotonic wall-clock duration.

    Stage timings are merged with previously recorded timings so
    each node's partial state update carries the cumulative map
    forward without discarding earlier measurements.
    """

    started = time.perf_counter()

    result = guarded_execution(operation, state, node_name)

    elapsed = time.perf_counter() - started

    if isinstance(result, dict):
        timings = dict(state.get("stage_timings", {}))

        timings[stage_name] = round(elapsed, 6)

        result["stage_timings"] = timings

    return result


def build_graph(
    settings: Settings | None = None,
    llm: BaseChatModel | None = None,
    checkpointer=None,
    enable_retrieval: bool = False,
    relevance_llm: BaseChatModel | None = None,
    enable_analytics: bool = False,
    enable_brief: bool = False,
    skill_llm: BaseChatModel | None = None,
    synthesis_llm: BaseChatModel | None = None,
):
    """Build and compile the TalentScout StateGraph.

    Args:
        settings:
            Validated application configuration.

        llm:
            Optional injected primary language model.
            Used for intake, planning and retrieval.

        checkpointer:
            Optional LangGraph checkpoint saver.

        enable_retrieval:
            Enable the Phase 2 real-world retrieval
            and relevance pipeline.

        relevance_llm:
            Optional independently injected relevance
            classification model.

        skill_llm:
            Optional independently injected skill
            extraction model.

        synthesis_llm:
            Optional independently injected report
            synthesis model.

    Returns:
        Compiled LangGraph workflow.
    """

    # -------------------------------------------------
    # 1. Initialize application dependencies
    # -------------------------------------------------

    settings = settings or get_settings()
    if enable_analytics and not enable_retrieval:
        raise ValueError("Analytics requires the retrieval pipeline.")

    if enable_brief and not enable_analytics:
        raise ValueError("Hiring brief generation requires market analytics.")

    # Model-aware admission registry: one conservative shared
    # quota scope for all resolved models, with per-model
    # controllers so telemetry and rate-limit attribution stay
    # scoped to the model that served each request. Tasks that
    # resolve to the same model share one controller instance,
    # preserving legacy single-controller behavior exactly.
    model_controllers = ModelControllerRegistry(settings)

    relevance_controller = model_controllers.controller_for(
        settings.resolved_relevance_model(),
    )

    skill_controller = model_controllers.controller_for(
        settings.resolved_skill_model(),
    )

    synthesis_controller = model_controllers.controller_for(
        settings.resolved_synthesis_model(),
    )

    injected_llm = llm is not None

    llm = llm if llm is not None else create_llm(settings)

    saver = checkpointer if checkpointer is not None else create_checkpointer()

    workflow = StateGraph(ScoutState)

    # -------------------------------------------------
    # 2. Phase 1 node wrappers
    # -------------------------------------------------

    def assessment_node(
        state: ScoutState,
    ) -> dict:
        return timed_execution(
            lambda current: assess_request(
                current,
                llm,
            ),
            state,
            "assess",
            "intake",
        )

    def planning_node(
        state: ScoutState,
    ) -> dict:
        return timed_execution(
            lambda current: plan_search(
                current,
                llm,
                settings,
            ),
            state,
            "plan",
            "planning",
        )

    def assessment_router(
        state: ScoutState,
    ):
        return after_assessment(
            state,
            settings.max_clarification_rounds,
        )

    # -------------------------------------------------
    # 3. Register Phase 1 nodes
    # -------------------------------------------------

    workflow.add_node(
        "assess",
        assessment_node,
    )

    # Do not wrap clarify with guarded_execution.
    # Native LangGraph interrupt signals must propagate
    # to the graph runtime.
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

    # -------------------------------------------------
    # 4. Configure Phase 1 edges
    # -------------------------------------------------

    workflow.add_edge(
        START,
        "assess",
    )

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

    workflow.add_edge(
        "unresolved",
        END,
    )

    # -------------------------------------------------
    # 5. Preserve planning-only execution
    # -------------------------------------------------
    #
    # Existing Phase 1 tests and planning-only CLI
    # execution must not require retrieval credentials
    # or instantiate the separate relevance model.

    if not enable_retrieval:
        workflow.add_edge(
            "plan",
            END,
        )

        return workflow.compile(checkpointer=saver)

    # -------------------------------------------------
    # 6. Initialize independent relevance model
    # -------------------------------------------------

    if relevance_llm is None:
        relevance_llm = llm if injected_llm else create_relevance_llm(settings)

    # Task-specific analytical models. Explicit injection wins.
    # Legacy behavior is preserved exactly: when no task-specific
    # model is configured, skill extraction reuses the relevance
    # model instance and report synthesis reuses the orchestration
    # model instance. A configured SKILL_MODEL or SYNTHESIS_MODEL
    # constructs an independent task model.
    if skill_llm is None:
        if settings.skill_model.strip():
            skill_llm = create_skill_llm(settings)

        else:
            skill_llm = relevance_llm

    if synthesis_llm is None:
        if settings.synthesis_model.strip():
            synthesis_llm = create_synthesis_llm(settings)

        else:
            synthesis_llm = llm

    # -------------------------------------------------
    # 7. Phase 2 node wrappers
    # -------------------------------------------------

    def retrieval_node(
        state: ScoutState,
        config: RunnableConfig,
    ) -> dict:
        return timed_execution(
            lambda current: retrieve_jobs(
                current,
                llm,
                settings,
                config=config,
            ),
            state,
            "retrieve_jobs",
            "retrieval",
        )

    def relevance_node(
        state: ScoutState,
        config: RunnableConfig,
    ) -> dict:
        return timed_execution(
            lambda current: filter_relevant_jobs(
                current,
                relevance_llm,
                settings,
                controller=relevance_controller,
                config=config,
            ),
            state,
            "filter_relevance",
            "relevance",
        )

    def broadening_node(
        state: ScoutState,
    ) -> dict:
        return guarded_execution(
            lambda current: broaden_search(
                current,
                settings,
            ),
            state,
            "broaden_search",
        )

    def coverage_router(
        state: ScoutState,
    ):
        if state.get("status") == "failed":
            return "end"

        return after_coverage(
            state,
            settings,
        )

    def continue_or_end(
        state: ScoutState,
    ):
        if state.get("status") == "failed":
            return "end"

        return "continue"

    # -------------------------------------------------
    # 8. Register Phase 2 nodes
    # -------------------------------------------------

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
        lambda state: finalize_retrieval(state, settings),
    )

    # -------------------------------------------------
    # 9. Connect planning to retrieval
    # -------------------------------------------------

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

    # -------------------------------------------------
    # 10. Connect retrieval to relevance assessment
    # -------------------------------------------------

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

    # -------------------------------------------------
    # 11. Configure bounded search broadening
    # -------------------------------------------------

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

    # -------------------------------------------------
    # 12. Configure finalization
    # -------------------------------------------------

    if enable_analytics:

        def market_node(state: ScoutState) -> dict:
            return timed_execution(
                analyze_market_node,
                state,
                "analyze_market",
                "market_analytics",
            )

        def skills_node(state: ScoutState, config: RunnableConfig) -> dict:
            return timed_execution(
                lambda current: extract_skills_node(
                    current,
                    skill_llm,
                    settings,
                    skill_controller,
                    config=config,
                ),
                state,
                "extract_skills",
                "skill_extraction",
            )

        def intelligence_node(state: ScoutState) -> dict:
            return timed_execution(
                finalize_intelligence_node,
                state,
                "finalize_intelligence",
                "intelligence",
            )

        workflow.add_node(
            "analyze_market",
            market_node,
        )

        workflow.add_node(
            "extract_skills",
            skills_node,
        )

        workflow.add_node(
            "finalize_intelligence",
            intelligence_node,
        )

        workflow.add_conditional_edges(
            "finalize_retrieval",
            continue_or_end,
            {
                "continue": "analyze_market",
                "end": END,
            },
        )

        workflow.add_conditional_edges(
            "analyze_market",
            continue_or_end,
            {
                "continue": "extract_skills",
                "end": END,
            },
        )

        workflow.add_conditional_edges(
            "extract_skills",
            continue_or_end,
            {
                "continue": "finalize_intelligence",
                "end": END,
            },
        )

        if enable_brief:

            def reporting_node(state: ScoutState, config: RunnableConfig) -> dict:
                return timed_execution(
                    lambda current: generate_brief_node(
                        current, config, synthesis_llm, synthesis_controller, settings
                    ),
                    state,
                    "generate_hiring_brief",
                    "brief_synthesis",
                )

            workflow.add_node("generate_hiring_brief", reporting_node)
            workflow.add_conditional_edges(
                "finalize_intelligence",
                continue_or_end,
                {"continue": "generate_hiring_brief", "end": END},
            )
            workflow.add_edge("generate_hiring_brief", END)
        else:
            workflow.add_edge("finalize_intelligence", END)

    else:
        workflow.add_edge(
            "finalize_retrieval",
            END,
        )

    # -------------------------------------------------
    # 13. Compile checkpoint-enabled workflow
    # -------------------------------------------------

    return workflow.compile(checkpointer=saver)
