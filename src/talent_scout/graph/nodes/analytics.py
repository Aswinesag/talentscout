from __future__ import annotations

import logging

from langchain_core.language_models import BaseChatModel

from talent_scout.analytics.aggregation import (
    analyze_market,
    resolve_reference_time,
)
from talent_scout.analytics.intelligence import (
    build_market_intelligence,
)
from talent_scout.analytics.skill_extraction import extract_skills
from talent_scout.config import Settings
from talent_scout.graph.state import ScoutState
from talent_scout.processing.completeness import verify_assessment_coverage
from talent_scout.processing.durable_assessments import (
    CheckpointMismatchError,
)
from talent_scout.processing.inference_budget import InferenceBudget
from talent_scout.processing.inference_controller import (
    InferenceController,
)
from talent_scout.processing.inference_policy import InferenceTask
from talent_scout.processing.recovery import (
    InvocationAccountingError,
    RecoveryIdentityError,
    canonical_thread_id,
    create_skill_store,
    execution_metadata_path,
    read_invocation_accounting,
    record_invocation_accounting,
)
from talent_scout.schemas.analytics import (
    AnalyticsContext,
    MarketAnalytics,
)
from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.retrieval import RetrievalStatistics
from talent_scout.schemas.skills import PostingSkillAssessment

logger = logging.getLogger(__name__)


def deserialize_postings(
    records: list[dict],
) -> list[JobPosting]:
    return [JobPosting.model_validate(record) for record in records]


def analyze_market_node(
    state: ScoutState,
) -> dict:
    plan = state["search_plan"]

    statistics = RetrievalStatistics.model_validate(state["retrieval_statistics"])

    raw = deserialize_postings(state.get("raw_postings", []))

    exact = deserialize_postings(state.get("relevant_postings", []))

    occupational = deserialize_postings(state.get("occupational_postings", []))

    raw_by_id = {posting.posting_id: posting for posting in raw}

    if len(raw_by_id) != len(raw):
        raise ValueError("Duplicate raw posting IDs.")

    if statistics.unique_postings != len(raw):
        raise ValueError("Raw posting count mismatch.")

    if statistics.relevant_postings != len(exact):
        raise ValueError("Exact-match posting count mismatch.")

    for posting in occupational:
        if raw_by_id.get(posting.posting_id) != posting:
            raise ValueError("Occupational posting differs from raw evidence.")

    context = AnalyticsContext(
        role=plan.primary_title,
        location=plan.location,
        country_code=plan.country_code,
        requested_currency=plan.currency,
        lookback_days=state.get(
            "active_lookback_days",
            plan.lookback_days,
        ),
        reference_time=resolve_reference_time(raw),
        coverage=statistics.coverage,
        retained_postings=len(raw),
        completed_assessments=(statistics.completed_assessments),
        failed_assessments=statistics.failed_assessments,
        pending_assessments=statistics.pending_assessments,
        retrieval_warnings=state.get(
            "retrieval_warnings",
            [],
        ),
    )

    market = analyze_market(
        exact_postings=exact,
        occupational_postings=occupational,
        context=context,
    )

    return {
        "market_analytics": market.model_dump(mode="json"),
        "skill_assessments": [],
        "skill_inference_statistics": {},
        "analytics_status": "running",
    }


def extract_skills_node(
    state: ScoutState,
    llm: BaseChatModel,
    settings: Settings,
    controller: InferenceController,
    config: dict | None = None,
) -> dict:
    postings = deserialize_postings(state.get("occupational_postings", []))

    # --------------------------------------------------------
    # 1. Restore durable skill checkpoint (Phase 5C)
    # --------------------------------------------------------

    recovery_store = None

    completed: dict[str, PostingSkillAssessment] = {}

    thread_id = None

    if config is not None:
        thread_id = (config.get("configurable") or {}).get("thread_id")

    warnings = list(state.get("retrieval_warnings", []))

    if settings.enable_durable_recovery and thread_id:
        try:
            canonical = canonical_thread_id(thread_id)

        except RecoveryIdentityError:
            canonical = None

            warnings.append(
                "Durable skill recovery skipped: "
                "thread identifier is not a canonical UUID."
            )

        if canonical:
            try:
                store = create_skill_store(
                    settings.checkpoint_root,
                    canonical,
                    settings=settings,
                    plan=state["search_plan"],
                    postings=postings,
                )

                restored = store.restore()

                controller.register_restored(restored)

                completed = dict(store.completed)

                recovery_store = store

                logger.info(
                    "Durable skill recovery restored %s assessments",
                    restored,
                )

            except CheckpointMismatchError as exc:
                recovery_store = None
                completed = {}

                warning = f"Durable skill checkpoint rejected: {exc}"

                warnings.append(warning)

                logger.warning("%s", warning)

    # --------------------------------------------------------
    # 2. Cumulative invocation accounting
    # --------------------------------------------------------
    #
    # Durable reservations from an interrupted execution are
    # counted before new provider invocations are admitted.
    # Execution-level accounting (Phase 5.2E2) survives
    # checkpoint fingerprint changes: an incompatible
    # assessment cache can never grant a fresh call budget.

    used_calls = recovery_store.calls_reserved if recovery_store is not None else 0

    metadata_calls = 0

    if settings.enable_durable_recovery and thread_id:
        try:
            metadata_calls = read_invocation_accounting(
                execution_metadata_path(settings.checkpoint_root, thread_id),
                "skills",
            )

        except InvocationAccountingError as exc:
            raise RuntimeError(
                "Durable invocation accounting is corrupted; "
                "recovery cannot proceed without risking an "
                "unbounded provider budget. "
                f"Resolution: remove or repair "
                f"{execution_metadata_path(settings.checkpoint_root, thread_id)}."
            ) from exc

    used_calls = max(used_calls, metadata_calls)

    if used_calls > settings.skill_max_model_calls:
        used_calls = settings.skill_max_model_calls

    if recovery_store is not None:

        def durable_reserve() -> None:
            recovery_store.reserve_call(max_calls=settings.skill_max_model_calls)

    else:
        durable_reserve = None

    budget = InferenceBudget(
        max_calls=settings.skill_max_model_calls,
        used_calls=used_calls,
        durable_reserve=durable_reserve,
    )

    assessments = extract_skills(
        postings=postings,
        llm=llm,
        settings=settings,
        controller=controller,
        budget=budget,
        durable_store=recovery_store,
        completed_assessments=completed,
    )

    # Task-scoped skill stage telemetry (Phase 5.2C). Stage
    # counters come directly from the controller's skills
    # stage so the histogram is never contaminated by the
    # cumulative global state of earlier stages.
    stage_statistics = controller.stage_statistics(InferenceTask.SKILLS)

    stage_statistics["total_wait_seconds"] = stage_statistics.pop(
        "admission_waiting_seconds",
        0.0,
    )

    stage_statistics["reserved_tokens"] = stage_statistics.pop(
        "reserved_tokens",
        0,
    )

    completed_count = sum(item.execution_status == "completed" for item in assessments)

    failed = sum(item.execution_status == "failed" for item in assessments)

    pending = sum(item.execution_status == "pending" for item in assessments)

    # --------------------------------------------------------
    # 3. Verify global assessment coverage
    # --------------------------------------------------------

    coverage_report = verify_assessment_coverage(
        [posting.posting_id for posting in postings],
        assessments,
        require_all_records=False,
    )

    if coverage_report.missing_ids:
        warnings.append(
            f"{len(coverage_report.missing_ids)} postings have no "
            "skill assessment record."
        )

    if settings.enable_durable_recovery and thread_id:
        record_invocation_accounting(
            execution_metadata_path(settings.checkpoint_root, thread_id),
            {"skills": budget.used_calls},
        )

    return {
        "skill_assessments": [
            assessment.model_dump(mode="json") for assessment in assessments
        ],
        "skill_inference_statistics": {
            **budget.as_dict(),
            **stage_statistics,
            "completed_assessments": completed_count,
            "failed_assessments": failed,
            "pending_assessments": pending,
            "assessment_coverage": {
                "expected": coverage_report.expected,
                "completed": coverage_report.completed,
                "failed": coverage_report.failed,
                "pending": coverage_report.pending,
                "missing_ids": list(coverage_report.missing_ids),
                "complete": coverage_report.complete,
            },
        },
        "retrieval_warnings": list(dict.fromkeys(warnings)),
    }


def finalize_intelligence_node(
    state: ScoutState,
) -> dict:
    market = MarketAnalytics.model_validate(state["market_analytics"])

    assessments = [
        PostingSkillAssessment.model_validate(record)
        for record in state.get("skill_assessments", [])
    ]

    plan = state["search_plan"]

    has_constraints = bool(plan.work_mode or plan.details)

    occupational_ids = [
        record["posting_id"] for record in state.get("occupational_postings", [])
    ]

    # --------------------------------------------------------
    # Global skill assessment coverage (Phase 5B)
    # --------------------------------------------------------

    coverage_report = verify_assessment_coverage(
        occupational_ids,
        assessments,
        require_all_records=False,
    )

    skill_statistics = dict(
        state.get(
            "skill_inference_statistics",
            {},
        )
    )

    skill_statistics["assessment_coverage"] = {
        "expected": coverage_report.expected,
        "completed": coverage_report.completed,
        "failed": coverage_report.failed,
        "pending": coverage_report.pending,
        "missing_ids": list(coverage_report.missing_ids),
        "complete": coverage_report.complete,
    }

    intelligence = build_market_intelligence(
        market=market,
        assessments=assessments,
        minimum_postings=plan.minimum_postings,
        has_mandatory_constraints=has_constraints,
        inference_statistics=skill_statistics,
    )

    skills = intelligence.occupational_skills

    incomplete_coverage = not coverage_report.complete or bool(
        coverage_report.missing_ids
    )

    limited = (
        market.context.coverage
        not in {
            "target_met",
            "sufficient",
        }
        or skills.failed_assessments > 0
        or skills.pending_assessments > 0
        or incomplete_coverage
    )

    return {
        "market_intelligence": intelligence.model_dump(mode="json"),
        "analytics_status": ("limited" if limited else "complete"),
    }
