from typing import Literal

from talent_scout.graph.state import ScoutState

AssessmentRoute = Literal[
    "clarify",
    "plan",
    "unresolved",
    "end",
]

ClarificationRoute = Literal[
    "assess",
    "end",
]


def after_assessment(
    state: ScoutState,
    max_rounds: int,
) -> AssessmentRoute:
    """Select the next node after ambiguity assessment."""

    if state.get("status") == "failed":
        return "end"

    questions = state.get(
        "clarification_questions",
        [],
    )

    if not questions:
        return "plan"

    completed_rounds = state.get(
        "clarification_rounds",
        0,
    )

    if completed_rounds >= max_rounds:
        return "unresolved"

    return "clarify"


def after_clarification(
    state: ScoutState,
) -> ClarificationRoute:
    """Reassess the request after valid human input."""

    if state.get("status") in {
        "needs_input",
        "failed",
    }:
        return "end"

    return "assess"
