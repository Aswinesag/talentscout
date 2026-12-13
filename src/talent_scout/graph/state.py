from typing import Literal, TypedDict

from talent_scout.schemas.clarification import (
    ClarificationRound,
)
from talent_scout.schemas.request import HiringRequest
from talent_scout.schemas.search import SearchPlan

AgentStatus = Literal[
    "intake",
    "clarifying",
    "ready",
    "needs_input",
    "retrieving",
    "filtering",
    "broadening",
    "retrieval_complete",
    "retrieval_limited",
    "failed",
]


class ScoutState(TypedDict, total=False):
    # Phase 1: Intake and planning
    raw_request: str
    hiring_request: HiringRequest

    clarification_questions: list[str]
    clarification_history: list[ClarificationRound]
    clarification_rounds: int

    assumptions: list[str]
    search_plan: SearchPlan

    errors: list[str]
    status: AgentStatus

    # Phase 2: Retrieval control
    search_retry_count: int
    active_lookback_days: int
    tool_calls_used: int

    retrieval_fatal_error: str | None
    retrieval_warnings: list[str]

    # Phase 2.1: Analytical cohorts
    occupational_postings: list[dict]
    cohort_statistics: dict

    # Phase 2.1: Inference accounting
    relevance_model_calls: int
    relevance_halted_reason: str | None
    relevance_inference_statistics: dict

    # Durable recovery: retrieval round identity for
    # per-round relevance checkpoints.
    relevance_round: int

    # Checkpoint-safe serialized records.
    raw_postings: list[dict]
    relevant_postings: list[dict]
    relevance_decisions: list[dict]

    search_attempts: list[dict]

    # Retrieval statistics
    duplicates_removed: int
    postings_dropped_due_to_cap: int
    retrieval_statistics: dict

    # Phase 3: Market intelligence
    market_analytics: dict

    skill_assessments: list[dict]

    skill_inference_statistics: dict

    market_intelligence: dict

    analytics_status: Literal[
        "running",
        "complete",
        "limited",
    ]

    # Phase 4: verified hiring brief
    hiring_brief: dict
    evidence_catalog: dict
    brief_selection: dict
    synthesis_statistics: dict
    brief_verification: dict
    brief_status: Literal["verified"]
    execution_status: Literal[
        "complete",
        "limited",
        "failed",
    ]

    # Sanitized task-to-model allocation recorded by the reporting
    # assembler. Declared explicitly: LangGraph drops undeclared
    # keys from node updates, which previously lost this metadata
    # before it reached the worker and artifact manifest.
    model_allocation: dict[str, str] | None

    # Phase 5.2C: monotonic stage wall-clock timings (seconds),
    # keyed by pipeline stage.
    stage_timings: dict[str, float]
