from __future__ import annotations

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
from talent_scout.processing.completeness import verify_assessment_coverage
from talent_scout.processing.durable_assessments import (
    CheckpointMismatchError,
)
from talent_scout.processing.inference_budget import (
    InferenceBudget,
)
from talent_scout.processing.inference_controller import (
    InferenceController,
)
from talent_scout.processing.inference_policy import InferenceTask
from talent_scout.processing.query_scheduler import (
    build_query_candidates,
    executed_query_keys,
)
from talent_scout.processing.recovery import (
    InvocationAccountingError,
    RecoveryIdentityError,
    canonical_thread_id,
    create_relevance_store,
    execution_metadata_path,
    read_invocation_accounting,
    read_retrieval_snapshot,
    record_invocation_accounting,
    retrieval_snapshot_path,
    update_execution_metadata,
    write_retrieval_snapshot,
)
from talent_scout.processing.relevance import (
    evaluate_relevance,
)
from talent_scout.processing.search_recovery import (
    execute_fallback_query,
)
from talent_scout.prompts.retrieval import RETRIEVAL_PROMPT
from talent_scout.providers.adzuna import AdzunaClient
from talent_scout.schemas.posting import JobPosting
from talent_scout.tools.jobs_search import (
    RetrievalSession,
    create_search_tool,
)

logger = logging.getLogger(__name__)

RELEVANCE_POLICY_VERSION = "2.1"


# ============================================================
# RETRIEVAL INITIALIZATION
# ============================================================


def initialize_retrieval(
    state: ScoutState,
) -> dict:
    """Initialize retrieval state and inference accounting."""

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


# ============================================================
# SEARCH BUDGET ALLOCATION
# ============================================================


def allocate_attempt_budget(
    attempt: int,
    previous_calls: int,
    settings: Settings,
) -> int:
    """Allocate search calls without exceeding the global budget."""

    remaining_total = max(
        0,
        settings.search_max_tool_calls - previous_calls,
    )

    if remaining_total == 0:
        return 0

    # The final permitted attempt receives all remaining calls.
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

    return min(
        attempt_budget,
        remaining_total,
    )


# ============================================================
# REAL JOB RETRIEVAL
# ============================================================


def retrieve_jobs(
    state: ScoutState,
    llm: BaseChatModel,
    settings: Settings,
    config: dict | None = None,
) -> dict:
    """
    Retrieve real job postings through bounded LangChain tools.

    Primary execution:
        LLM selects approved search queries.

    Recovery execution:
        Deterministic scheduler selects approved queries when
        model-driven tool calling becomes unavailable or invalid.

    Both execution paths share the same retrieval session,
    query restrictions, deduplication rules and search budgets.
    """

    plan = state["search_plan"]

    attempt = state.get(
        "search_retry_count",
        0,
    )

    active_lookback_days = state.get(
        "active_lookback_days",
        plan.lookback_days,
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

    # --------------------------------------------------------
    # 1. Allocate bounded search budget
    # --------------------------------------------------------

    attempt_budget = allocate_attempt_budget(
        attempt=attempt,
        previous_calls=previous_calls,
        settings=settings,
    )

    if attempt_budget <= 0:
        warnings.append("Total retrieval tool-call budget exhausted.")

        return {
            "retrieval_warnings": list(dict.fromkeys(warnings)),
            "status": "filtering",
        }

    if len(existing_postings) >= settings.search_max_postings:
        warnings.append("Maximum retained posting limit reached.")

        return {
            "retrieval_warnings": list(dict.fromkeys(warnings)),
            "status": "filtering",
        }

    # --------------------------------------------------------
    # 1a. Reuse a compatible retrieval snapshot (Phase 5.2E3)
    # --------------------------------------------------------
    #
    # Assessment-level recovery reuses already retrieved,
    # validated postings instead of automatically issuing new
    # Adzuna requests. Incompatible or corrupted snapshots are
    # ignored and a fresh retrieval proceeds. This is not
    # LangGraph execution recovery.

    thread_id = None

    if config is not None:
        thread_id = (config.get("configurable") or {}).get("thread_id")

    if (
        settings.enable_durable_recovery
        and thread_id
        and not existing_postings
        and attempt == 0
    ):
        try:
            snapshot = read_retrieval_snapshot(
                retrieval_snapshot_path(settings.checkpoint_root, thread_id),
                hiring_request=state["hiring_request"].model_dump(mode="json"),
                search_plan=plan.model_dump(mode="json"),
                round_index=state.get("relevance_round", 0),
                lookback_days=active_lookback_days,
            )

        except RecoveryIdentityError:
            snapshot = None

        if snapshot is not None:
            warnings.append(
                "Reused validated retrieval snapshot from durable "
                "recovery storage; no new provider search requests "
                "were issued."
            )

            return {
                "raw_postings": snapshot["postings"],
                "search_attempts": snapshot.get("search_attempts", []),
                "tool_calls_used": snapshot.get("tool_calls_used", 0),
                "retrieval_warnings": list(dict.fromkeys(warnings)),
                "status": "filtering",
            }

    logger.info(
        "Retrieval attempt %s | lookback=%s days | "
        "tool budget=%s | previous unique postings=%s",
        attempt,
        active_lookback_days,
        attempt_budget,
        len(existing_postings),
    )

    # --------------------------------------------------------
    # 2. Initialize the real provider and retrieval session
    # --------------------------------------------------------

    with AdzunaClient(settings) as client:
        session = RetrievalSession(
            plan=plan,
            client=client,
            attempt=attempt,
            lookback_days=active_lookback_days,
            max_tool_calls=attempt_budget,
            max_postings=settings.search_max_postings,
            postings=existing_postings,
            previous_attempts=previous_attempts,
            executed_queries=executed_query_keys(previous_attempts),
        )

        search_tool = create_search_tool(session)

        fallback_mode = False
        fallback_calls = 0
        consecutive_invalid_turns = 0

        # ----------------------------------------------------
        # 3. Bind the LangChain tool to the retrieval model
        # ----------------------------------------------------

        agent = None

        try:
            agent = llm.bind_tools([search_tool])

        except Exception as exc:
            fallback_mode = True

            warnings.append(
                f"Retrieval tool binding failed: "
                f"{type(exc).__name__}. "
                "Activated deterministic search recovery."
            )

            logger.warning(
                "Retrieval tool binding failed: %s",
                type(exc).__name__,
            )

        # ----------------------------------------------------
        # 4. Establish the raw collection target
        # ----------------------------------------------------
        #
        # The raw collection target is intentionally larger
        # than the minimum required exact-match cohort.
        #
        # The hard retention cap remains authoritative.

        collection_target = min(
            settings.search_max_postings,
            len(existing_postings)
            + max(
                plan.target_postings,
                plan.minimum_postings * 3,
            ),
        )

        # Additional orchestration iterations allow recovery
        # from invalid model responses without increasing
        # the actual search-call budget.
        max_model_turns = attempt_budget * 2 + 3

        # ----------------------------------------------------
        # 5. Execute bounded retrieval orchestration
        # ----------------------------------------------------

        for _ in range(max_model_turns):
            # ------------------------------------------------
            # 5.1 Enforce hard execution limits
            # ------------------------------------------------

            if (
                session.remaining_calls <= 0
                or session.fatal_error
                or len(session.postings) >= settings.search_max_postings
            ):
                break

            # ------------------------------------------------
            # 5.2 Rebuild eligible search candidates
            # ------------------------------------------------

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

            # ------------------------------------------------
            # 5.3 Deterministic fallback execution
            # ------------------------------------------------
            #
            # Once fallback mode is activated, it remains
            # active for the current retrieval attempt.
            #
            # The same LangChain tool is invoked, ensuring
            # identical validation and budget enforcement.

            if fallback_mode:
                fallback_calls += 1

                recovered = execute_fallback_query(
                    search_tool=search_tool,
                    session=session,
                    candidates=candidates,
                )

                if not recovered:
                    warnings.append(
                        "Deterministic search recovery "
                        "could not execute an approved query."
                    )

                    logger.warning(
                        "Deterministic recovery stopped "
                        "without recording a search attempt."
                    )

                    break

                continue

            # ------------------------------------------------
            # 5.4 Construct compact model context
            # ------------------------------------------------

            context = {
                "search_plan": plan.model_dump(mode="json"),
                "active_lookback_days": (session.lookback_days),
                "attempt": attempt,
                "remaining_tool_calls": (session.remaining_calls),
                "unique_postings": len(session.postings),
                "collection_target": collection_target,
                "available_queries": [candidate.as_dict() for candidate in candidates],
                "search_history": history,
                "instruction": (
                    "Select one available query and execute search_jobs now."
                ),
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

            # ------------------------------------------------
            # 5.5 Invoke the retrieval model
            # ------------------------------------------------

            if agent is None:
                fallback_mode = True

                warnings.append(
                    "Retrieval model unavailable. "
                    "Activated deterministic search recovery."
                )

                continue

            try:
                response = agent.invoke(messages)

            except Exception as exc:
                warnings.append(
                    f"Retrieval model failed: "
                    f"{type(exc).__name__}. "
                    "Activated deterministic search recovery."
                )

                logger.warning(
                    "Retrieval model invocation failed: %s",
                    type(exc).__name__,
                )

                fallback_mode = True

                continue

            # ------------------------------------------------
            # 5.6 Validate model response
            # ------------------------------------------------

            if not isinstance(
                response,
                AIMessage,
            ):
                warnings.append(
                    "Unexpected retrieval model response. "
                    "Activated deterministic search recovery."
                )

                logger.warning(
                    "Unexpected retrieval response type: %s",
                    type(response).__name__,
                )

                fallback_mode = True

                continue

            if not response.tool_calls:
                consecutive_invalid_turns += 1

                logger.warning(
                    "Retrieval model returned no tool calls | invalid turns=%s",
                    consecutive_invalid_turns,
                )

                if consecutive_invalid_turns >= 2:
                    warnings.append(
                        "Retrieval model repeatedly returned "
                        "no tool calls. Activated deterministic "
                        "search recovery."
                    )

                    fallback_mode = True

                continue

            # ------------------------------------------------
            # 5.7 Execute model-selected tool calls
            # ------------------------------------------------

            before_attempts = len(session.attempts)

            for call in response.tool_calls:
                if (
                    session.remaining_calls <= 0
                    or session.fatal_error
                    or len(session.postings) >= settings.search_max_postings
                ):
                    break

                # Reject unknown tools while accounting for
                # invalid selections against the call budget.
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
                    # Validation failures may occur before
                    # entering the actual search tool.
                    #
                    # Count those failures without counting
                    # an already recorded invocation twice.
                    if session.tool_calls == before_calls:
                        session.tool_calls += 1

                    warnings.append(
                        f"Search tool execution failed: {type(exc).__name__}."
                    )

                    logger.warning(
                        "Search tool execution failed: %s",
                        type(exc).__name__,
                    )

            # ------------------------------------------------
            # 5.8 Detect invalid or nonproductive selections
            # ------------------------------------------------
            #
            # A rejected tool call does not count as valid
            # provider execution, even if it creates a
            # search-attempt record.

            new_attempts = session.attempts[before_attempts:]

            valid_attempt_recorded = any(
                record.status
                in {
                    "success",
                    "empty",
                    "failed",
                }
                for record in new_attempts
            )

            if valid_attempt_recorded:
                consecutive_invalid_turns = 0

            else:
                consecutive_invalid_turns += 1

                logger.warning(
                    "No valid provider search recorded | invalid turns=%s",
                    consecutive_invalid_turns,
                )

                if consecutive_invalid_turns >= 2:
                    fallback_mode = True

                    warnings.append(
                        "Repeated invalid retrieval tool calls. "
                        "Activated deterministic search recovery."
                    )

        # ----------------------------------------------------
        # 6. Collect execution warnings
        # ----------------------------------------------------

        if fallback_calls:
            warnings.append(
                "Deterministic search recovery attempted "
                f"{fallback_calls} approved queries."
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

        # Record attempts from both the model-driven
        # and deterministic recovery execution paths.
        combined_attempts = previous_attempts + [
            record.model_dump(mode="json") for record in session.attempts
        ]

        successful_searches = sum(
            record["status"]
            in {
                "success",
                "empty",
            }
            for record in combined_attempts
        )

        if successful_searches == 0:
            warnings.append(
                "No successful provider search has been "
                "recorded so far. Market demand cannot "
                "be inferred from this retrieval outcome."
            )

        logger.info(
            "Retrieval attempt complete | "
            "unique=%s | tool calls=%s | "
            "duplicates=%s | fallback calls=%s",
            len(session.postings),
            session.tool_calls,
            session.duplicates_removed,
            fallback_calls,
        )

        # ----------------------------------------------------
        # 7. Return checkpoint-safe graph state
        # ----------------------------------------------------

        snapshot_postings = [
            posting.model_dump(mode="json") for posting in session.postings
        ]

        if settings.enable_durable_recovery and thread_id:
            try:
                write_retrieval_snapshot(
                    retrieval_snapshot_path(settings.checkpoint_root, thread_id),
                    thread_id=thread_id,
                    hiring_request=state["hiring_request"].model_dump(mode="json"),
                    search_plan=plan.model_dump(mode="json"),
                    round_index=state.get("relevance_round", 0),
                    lookback_days=active_lookback_days,
                    postings=snapshot_postings,
                    search_attempts=combined_attempts,
                    tool_calls_used=previous_calls + session.tool_calls,
                )

            except Exception as exc:
                logger.warning(
                    "Retrieval snapshot persistence failed: %s",
                    type(exc).__name__,
                )

        return {
            "raw_postings": snapshot_postings,
            "search_attempts": combined_attempts,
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


# ============================================================
# RATE-AWARE RELEVANCE FILTERING
# ============================================================


def filter_relevant_jobs(
    state: ScoutState,
    llm: BaseChatModel,
    settings: Settings | None = None,
    controller: InferenceController | None = None,
    config: dict | None = None,
) -> dict:
    """
    Classify retrieved postings and construct analytical cohorts.

    Guarantees:
        - Completed assessments are reused, including those
          restored from durable round checkpoints.
        - Failed and pending assessments are not treated
          as completed semantic decisions.
        - The inference budget survives search broadening.
        - The shared controller enforces rate-aware admission.
        - Occupational and exact-match cohorts remain separate.
        - Assessment coverage is verified against the full
          expected posting cohort.
    """

    settings = settings or get_settings()

    if controller is None:
        controller = InferenceController(settings)

    # Record the sanitized effective model allocation once per
    # execution so artifacts and recovery diagnostics reflect the
    # models that actually served each analytical task. Model
    # identifiers only; credentials are never included.
    if settings.enable_durable_recovery and config is not None:
        metadata_thread_id = (config.get("configurable") or {}).get("thread_id")

        if metadata_thread_id:
            update_execution_metadata(
                execution_metadata_path(settings.checkpoint_root, metadata_thread_id),
                {"model_allocation": settings.effective_model_allocation()},
            )

    # --------------------------------------------------------
    # 1. Restore normalized postings
    # --------------------------------------------------------

    postings = [
        JobPosting.model_validate(record)
        for record in state.get(
            "raw_postings",
            [],
        )
    ]

    posting_ids = {posting.posting_id for posting in postings}

    # --------------------------------------------------------
    # 2. Restore compatible completed assessments
    # --------------------------------------------------------
    #
    # Legacy records and unfinished assessments must
    # not be reused as completed decisions.

    cached_decisions = load_completed_assessments(
        state.get(
            "relevance_decisions",
            [],
        ),
        policy_version=RELEVANCE_POLICY_VERSION,
    )

    existing_decisions = {
        posting_id: decision
        for posting_id, decision in cached_decisions.items()
        if posting_id in posting_ids
    }

    warnings = list(
        state.get(
            "retrieval_warnings",
            [],
        )
    )

    # --------------------------------------------------------
    # 3. Restore durable round checkpoint (Phase 5C)
    # --------------------------------------------------------

    recovery_store = None

    thread_id = None

    if config is not None:
        thread_id = (config.get("configurable") or {}).get("thread_id")

    if settings.enable_durable_recovery and thread_id:
        try:
            canonical = canonical_thread_id(thread_id)

        except RecoveryIdentityError:
            canonical = None

            warnings.append(
                "Durable relevance recovery skipped: "
                "thread identifier is not a canonical UUID."
            )

        if canonical:
            round_index = state.get("relevance_round", 0)

            try:
                store = create_relevance_store(
                    settings.checkpoint_root,
                    canonical,
                    round_index,
                    settings=settings,
                    plan=state["search_plan"],
                    postings=postings,
                )

                restored = store.restore()

                controller.register_restored(restored)

                for posting_id, decision in store.completed.items():
                    if posting_id in posting_ids:
                        existing_decisions[posting_id] = decision

                recovery_store = store

                logger.info(
                    "Durable relevance recovery | round=%s | restored=%s",
                    round_index,
                    restored,
                )

            except CheckpointMismatchError as exc:
                # Incompatible checkpoints are never silently
                # overwritten; recovery stays disabled for this
                # round and the incompatibility is reported.
                recovery_store = None

                warning = f"Durable relevance checkpoint rejected: {exc}"

                warnings.append(warning)

                logger.warning("%s", warning)

    pending = [
        posting for posting in postings if posting.posting_id not in existing_decisions
    ]

    # --------------------------------------------------------
    # 4. Restore cumulative inference budget
    # --------------------------------------------------------
    #
    # Search broadening must not reset model-call accounting.
    # Durable reservations of the interrupted round are added
    # conservatively on top of previously completed rounds.

    state_calls = state.get(
        "relevance_model_calls",
        0,
    )

    store_reserved = recovery_store.calls_reserved if recovery_store is not None else 0

    # Execution-level invocation accounting (Phase 5.2E2) is
    # persisted independently of reusable assessment content.
    # A checkpoint fingerprint mismatch disables assessment
    # recovery but must never grant a fresh call budget.
    metadata_calls = 0

    if settings.enable_durable_recovery and thread_id:
        try:
            metadata_calls = read_invocation_accounting(
                execution_metadata_path(settings.checkpoint_root, thread_id),
                "relevance",
            )

        except InvocationAccountingError as exc:
            # Corrupted accounting fails safely with an
            # actionable error instead of proceeding with a
            # fresh budget.
            raise RuntimeError(
                "Durable invocation accounting is corrupted; "
                "recovery cannot proceed without risking an "
                "unbounded provider budget. "
                f"Resolution: remove or repair "
                f"{execution_metadata_path(settings.checkpoint_root, thread_id)}."
            ) from exc

    used_calls = max(state_calls, store_reserved, metadata_calls)

    durable_max_calls = max(
        1,
        settings.relevance_max_model_calls - state_calls,
    )

    halted_reason = state.get(
        "relevance_halted_reason",
    )

    if used_calls > settings.relevance_max_model_calls:
        used_calls = settings.relevance_max_model_calls

        halted_reason = halted_reason or (
            "Cumulative relevance inference budget exhausted."
        )

    if recovery_store is not None:

        def durable_reserve() -> None:
            recovery_store.reserve_call(max_calls=durable_max_calls)

    else:
        durable_reserve = None

    budget = InferenceBudget(
        max_calls=settings.relevance_max_model_calls,
        used_calls=used_calls,
        halted_reason=halted_reason,
        durable_reserve=durable_reserve,
    )

    logger.info(
        "Relevance filtering | total=%s | "
        "completed cache=%s | pending=%s | "
        "remaining model calls=%s",
        len(postings),
        len(existing_decisions),
        len(pending),
        budget.remaining_calls,
    )

    # --------------------------------------------------------
    # 5. Evaluate unfinished postings
    # --------------------------------------------------------

    if pending:
        decisions = evaluate_relevance(
            postings=pending,
            plan=state["search_plan"],
            llm=llm,
            batch_size=settings.relevance_batch_size,
            max_batch_characters=(settings.relevance_max_batch_characters),
            budget=budget,
            max_attempts=(settings.relevance_max_attempts),
            controller=controller,
            durable_store=recovery_store,
        )

        existing_decisions.update(
            {decision.posting_id: decision for decision in decisions}
        )

    # --------------------------------------------------------
    # 6. Restore original posting order
    # --------------------------------------------------------

    ordered_decisions = [existing_decisions[posting.posting_id] for posting in postings]

    # --------------------------------------------------------
    # 7. Verify global assessment coverage
    # --------------------------------------------------------

    coverage_report = verify_assessment_coverage(
        sorted(posting_ids),
        ordered_decisions,
        require_all_records=False,
    )

    # --------------------------------------------------------
    # 8. Construct analytical cohorts
    # --------------------------------------------------------
    #
    # Only completed assessments may contribute confirmed
    # evidence to the occupational and exact-match cohorts.
    #
    # Failed and pending assessments remain visible in
    # execution statistics and serialized decisions.

    cohorts = build_cohorts(
        postings,
        ordered_decisions,
    )

    execution_statistics = assessment_statistics(ordered_decisions)

    incomplete_count = (
        execution_statistics["failed_assessments"]
        + execution_statistics["pending_assessments"]
    )

    # --------------------------------------------------------
    # 9. Collect relevance execution warnings
    # --------------------------------------------------------

    if budget.halted_reason:
        warnings.append(budget.halted_reason)

    if coverage_report.missing_ids:
        warnings.append(
            f"{len(coverage_report.missing_ids)} postings have no "
            "relevance assessment record."
        )

    if incomplete_count:
        warnings.append(
            f"{incomplete_count} postings have incomplete "
            "relevance assessments. These postings must "
            "not be interpreted as evidence of absent "
            "market demand."
        )

    if budget.remaining_calls == 0 and incomplete_count > 0:
        warnings.append("Relevance inference budget exhausted.")

    # --------------------------------------------------------
    # 10. Merge cohort and inference statistics
    # --------------------------------------------------------

    cohort_statistics = {
        **cohorts.statistics(),
        **execution_statistics,
    }

    inference_statistics = {
        **budget.as_dict(),
        **controller.statistics(),
        # Task-scoped relevance telemetry (Phase 5.2C): the
        # stage histogram is authoritative for this stage and
        # cannot be contaminated by other stages or by
        # cumulative counters from earlier retrieval rounds.
        "batch_size_distribution": controller.stage_statistics(InferenceTask.RELEVANCE)[
            "batch_size_distribution"
        ],
        **execution_statistics,
        "assessment_coverage": {
            "expected": coverage_report.expected,
            "completed": coverage_report.completed,
            "failed": coverage_report.failed,
            "pending": coverage_report.pending,
            "missing_ids": list(coverage_report.missing_ids),
            "complete": coverage_report.complete,
        },
    }

    logger.info(
        "Relevance complete | "
        "occupational=%s | exact=%s | "
        "completed=%s | failed=%s | pending=%s | "
        "model calls=%s",
        len(cohorts.occupational),
        len(cohorts.exact),
        execution_statistics["completed_assessments"],
        execution_statistics["failed_assessments"],
        execution_statistics["pending_assessments"],
        budget.used_calls,
    )

    if settings.enable_durable_recovery and thread_id:
        metadata_path = execution_metadata_path(
            settings.checkpoint_root,
            thread_id,
        )

        update_execution_metadata(
            metadata_path,
            {
                "thread_id": thread_id,
                "relevance_round": state.get("relevance_round", 0),
                "hiring_request": state["hiring_request"].model_dump(mode="json"),
                "search_plan": state["search_plan"].model_dump(mode="json"),
                "relevance": {
                    "completed": coverage_report.completed,
                    "failed": coverage_report.failed,
                    "pending": coverage_report.pending,
                    "model_calls": budget.used_calls,
                    "halted_reason": budget.halted_reason,
                },
            },
        )

        record_invocation_accounting(
            metadata_path,
            {"relevance": budget.used_calls},
        )

    # --------------------------------------------------------
    # 11. Return checkpoint-safe graph state
    # --------------------------------------------------------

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
        "cohort_statistics": cohort_statistics,
        "relevance_model_calls": budget.used_calls,
        "relevance_halted_reason": (budget.halted_reason),
        "relevance_inference_statistics": (inference_statistics),
        "retrieval_warnings": list(dict.fromkeys(warnings)),
        "status": "filtering",
    }
