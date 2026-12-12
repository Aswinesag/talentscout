from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import BaseMessage

from talent_scout.config import Settings
from talent_scout.processing.rate_limiter import (
    RateLimiter,
    estimate_tokens,
    parse_retry_after,
)

logger = logging.getLogger(__name__)


class InferenceController:
    """Rate-aware admission and accounting for model requests."""

    def __init__(
        self,
        settings: Settings,
        limiter: RateLimiter | None = None,
    ) -> None:

        self.settings = settings

        self.limiter = limiter or RateLimiter(
            tokens_per_minute=(settings.relevance_tokens_per_minute),
            requests_per_minute=(settings.relevance_requests_per_minute),
            max_wait_seconds=(settings.relevance_max_wait_seconds),
        )

        self.rate_limit_events = 0
        self.successful_requests = 0
        self.failed_requests = 0

    def estimate_request(
        self,
        messages: list[BaseMessage],
    ) -> int:

        serialized = json.dumps(
            [
                {
                    "type": message.type,
                    "content": message.content,
                }
                for message in messages
            ],
            ensure_ascii=False,
        )

        return (
            estimate_tokens(serialized)
            + self.settings.relevance_schema_token_reserve
            + self.settings.relevance_output_token_reserve
        )

    def acquire(
        self,
        messages: list[BaseMessage],
    ) -> None:

        tokens = self.estimate_request(messages)

        logger.info(
            "Inference admission | estimated tokens=%s",
            tokens,
        )

        self.limiter.acquire(tokens)

    def register_success(self) -> None:
        self.successful_requests += 1

    def register_failure(self) -> None:
        self.failed_requests += 1

    def register_rate_limit(
        self,
        error: Exception,
        attempt: int,
    ) -> float:

        self.rate_limit_events += 1

        response = getattr(
            error,
            "response",
            None,
        )

        headers = getattr(
            response,
            "headers",
            {},
        )

        delay = parse_retry_after(headers.get("retry-after"))

        if delay is None:
            delay = min(
                60.0 * (2**attempt),
                120.0,
            )

        # Preserve the provider's requested delay.
        self.limiter.defer(delay)

        logger.warning(
            "Provider cooldown registered | %.2fs",
            delay,
        )

        return delay

    def statistics(self) -> dict[str, Any]:
        return {
            **self.limiter.statistics(),
            "rate_limit_events": (self.rate_limit_events),
            "successful_requests": (self.successful_requests),
            "failed_requests": (self.failed_requests),
        }
