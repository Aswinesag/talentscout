from langgraph.types import interrupt

from talent_scout.graph.state import ScoutState
from talent_scout.schemas.clarification import (
    ClarificationRound,
)


def clarify(state: ScoutState) -> dict:
    """Pause graph execution and collect human clarification."""

    questions = state.get(
        "clarification_questions",
        [],
    )

    current_round = state.get(
        "clarification_rounds",
        0,
    )

    if not questions:
        return {
            "status": "failed",
            "errors": ["Clarification requested without questions."],
        }

    # Native LangGraph interruption.
    #
    # The graph checkpoints its execution state and
    # returns control to the calling application.
    #
    # On Command(resume=...), this node restarts and
    # interrupt() returns the supplied human response.

    response = interrupt(
        {
            "kind": "clarification",
            "questions": questions,
            "round": current_round + 1,
        }
    )

    # Execution continues here after human input.

    if not isinstance(response, list):
        return {
            "status": "needs_input",
            "errors": ["Clarification response must be a list."],
        }

    if len(response) != len(questions):
        return {
            "status": "needs_input",
            "errors": ["Expected one answer per clarification question."],
        }

    if not all(isinstance(answer, str) for answer in response):
        return {
            "status": "needs_input",
            "errors": ["All clarification answers must be text."],
        }

    entry = ClarificationRound(
        questions=questions,
        answers=[answer.strip() for answer in response],
    )

    previous_history = state.get(
        "clarification_history",
        [],
    )

    return {
        "clarification_history": [
            *previous_history,
            entry,
        ],
        "clarification_rounds": current_round + 1,
        "status": "clarifying",
        "errors": [],
    }


def unresolved(state: ScoutState) -> dict:
    """Terminate safely when ambiguity cannot be resolved."""

    questions = state.get(
        "clarification_questions",
        [],
    )

    errors = ["Clarification limit reached. The hiring request remains ambiguous."]

    if questions:
        errors.append("Unresolved information: " + "; ".join(questions))

    errors.append("Start a new run with a more specific role and geographic location.")

    return {
        "status": "needs_input",
        "errors": errors,
    }
