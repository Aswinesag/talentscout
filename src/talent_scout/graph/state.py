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
    "failed",
]


class ScoutState(TypedDict, total=False):
    """Central state contract for TalentScout."""

    # Original user input
    raw_request: str

    # Structured hiring intent
    hiring_request: HiringRequest

    # Human-in-the-loop state
    clarification_questions: list[str]

    clarification_history: list[ClarificationRound]

    clarification_rounds: int

    # Explicit assumptions and inferences
    assumptions: list[str]

    # Validated retrieval instructions
    search_plan: SearchPlan

    # Execution diagnostics
    errors: list[str]

    # Current workflow status
    status: AgentStatus
