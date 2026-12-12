from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def execute_fallback_query(
    search_tool: Any,
    session: Any,
    candidates: list,
) -> bool:
    """Execute one approved candidate through the existing tool."""

    if (
        not candidates
        or session.remaining_calls <= 0
        or session.fatal_error
        or len(session.postings) >= session.max_postings
    ):
        return False

    candidate = candidates[0]
    query = candidate.as_dict()

    before_calls = session.tool_calls
    before_attempts = len(session.attempts)

    logger.warning(
        "Deterministic search recovery | title=%s | page=%s",
        query["title"],
        query["page"],
    )

    try:
        output = search_tool.invoke(
            {
                "title": query["title"],
                "page": query["page"],
            }
        )

        result = json.loads(output)

        logger.info(
            "Fallback result | status=%s | new=%s",
            result.get("status"),
            result.get("new_unique_count"),
        )

    except Exception as exc:
        if session.tool_calls == before_calls:
            session.tool_calls += 1

        logger.warning(
            "Fallback execution failed: %s",
            type(exc).__name__,
        )

    return len(session.attempts) > before_attempts
