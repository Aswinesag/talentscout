from __future__ import annotations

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
from talent_scout.processing.inference_budget import InferenceBudget
from talent_scout.processing.inference_controller import (
    InferenceController,
)
from talent_scout.schemas.analytics import (
    AnalyticsContext,
    MarketAnalytics,
)
from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.retrieval import RetrievalStatistics
from talent_scout.schemas.skills import PostingSkillAssessment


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
) -> dict:
    postings = deserialize_postings(state.get("occupational_postings", []))

    budget = InferenceBudget(
        max_calls=settings.skill_max_model_calls,
    )

    before = controller.statistics()

    assessments = extract_skills(
        postings=postings,
        llm=llm,
        settings=settings,
        controller=controller,
        budget=budget,
    )

    after = controller.statistics()

    counters = (
        "requests_admitted",
        "estimated_tokens_reserved",
        "total_wait_seconds",
        "rate_limit_events",
        "successful_requests",
        "failed_requests",
    )

    stage_statistics = {
        key: round(
            after.get(key, 0) - before.get(key, 0),
            3,
        )
        for key in counters
    }

    completed = sum(item.execution_status == "completed" for item in assessments)

    failed = sum(item.execution_status == "failed" for item in assessments)

    pending = sum(item.execution_status == "pending" for item in assessments)

    return {
        "skill_assessments": [
            assessment.model_dump(mode="json") for assessment in assessments
        ],
        "skill_inference_statistics": {
            **budget.as_dict(),
            **stage_statistics,
            "completed_assessments": completed,
            "failed_assessments": failed,
            "pending_assessments": pending,
        },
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

    intelligence = build_market_intelligence(
        market=market,
        assessments=assessments,
        minimum_postings=plan.minimum_postings,
        has_mandatory_constraints=has_constraints,
        inference_statistics=state.get(
            "skill_inference_statistics",
            {},
        ),
    )

    skills = intelligence.occupational_skills

    limited = (
        market.context.coverage
        not in {
            "target_met",
            "sufficient",
        }
        or skills.failed_assessments > 0
        or skills.pending_assessments > 0
    )

    return {
        "market_intelligence": intelligence.model_dump(mode="json"),
        "analytics_status": ("limited" if limited else "complete"),
    }
