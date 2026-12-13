from __future__ import annotations

import logging

from langchain_core.runnables import RunnableConfig

from talent_scout.evidence.verification import EvidenceVerificationError
from talent_scout.graph.state import ScoutState
from talent_scout.reporting.assembler import (
    generate_hiring_brief,
)

logger = logging.getLogger(__name__)


def generate_brief_node(
    state: ScoutState,
    config: RunnableConfig,
    llm,
    controller,
    settings=None,
) -> dict:
    thread_id = config["configurable"]["thread_id"]

    try:
        return generate_hiring_brief(
            state,
            thread_id,
            llm=llm,
            controller=controller,
            settings=settings,
        )

    except EvidenceVerificationError as exc:
        # The verification messages are fixed diagnostic strings;
        # they never contain prompts, provider payloads or
        # credentials. Logging the condition makes the exact
        # failed verification diagnosable after the fact.
        logger.error(
            "Hiring brief verification failed: %s",
            exc,
        )

        raise

    except ValueError as exc:
        logger.error(
            "Hiring brief generation failed validation: %s: %s",
            type(exc).__name__,
            str(exc)[:200],
        )

        raise
