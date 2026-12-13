from __future__ import annotations

from langchain_core.runnables import RunnableConfig

from talent_scout.graph.state import ScoutState
from talent_scout.reporting.assembler import (
    generate_hiring_brief,
)


def generate_brief_node(
    state: ScoutState,
    config: RunnableConfig,
    llm,
    controller,
) -> dict:
    thread_id = config["configurable"]["thread_id"]

    return generate_hiring_brief(
        state,
        thread_id,
        llm=llm,
        controller=controller,
    )
