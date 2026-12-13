from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any

from langchain_core.messages import BaseMessage

from talent_scout.config import Settings
from talent_scout.processing.inference_policy import (
    InferenceTask,
    get_policy,
)
from talent_scout.processing.rate_limiter import (
    RateLimiter,
    Reservation,
    estimate_tokens,
    parse_retry_after,
)

logger = logging.getLogger(__name__)


def extract_token_usage(raw_response: Any) -> int | None:
    usage = getattr(raw_response, "usage_metadata", None)

    if not isinstance(usage, Mapping):
        metadata = getattr(
            raw_response,
            "response_metadata",
            None,
        )

        if isinstance(metadata, Mapping):
            usage = metadata.get("token_usage")

    if not isinstance(usage, Mapping):
        return None

    total = usage.get("total_tokens")

    if isinstance(total, int) and not isinstance(total, bool) and total > 0:
        return total

    input_tokens = usage.get(
        "input_tokens",
        usage.get("prompt_tokens"),
    )

    output_tokens = usage.get(
        "output_tokens",
        usage.get("completion_tokens"),
    )

    if all(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0
        for value in (input_tokens, output_tokens)
    ):
        total = input_tokens + output_tokens
        return total if total > 0 else None

    return None


class InferenceController:
    """Shared, rate-aware inference admission and accounting."""

    def __init__(
        self,
        settings: Settings,
        limiter: RateLimiter | None = None,
        *,
        allow_token_refunds: bool = False,
    ) -> None:
        self.settings = settings

        self.limiter = limiter or RateLimiter(
            tokens_per_minute=(settings.relevance_tokens_per_minute),
            requests_per_minute=(settings.relevance_requests_per_minute),
            max_wait_seconds=(settings.relevance_max_wait_seconds),
        )

        self.allow_token_refunds = allow_token_refunds

        self.rate_limit_events = 0
        self.successful_requests = 0
        self.failed_requests = 0

        self.actual_tokens_reported = 0
        self.requests_with_usage = 0
        self.requests_without_usage = 0
        self.reconciled_requests = 0

        self.logical_invocations = 0
        self.oversized_records = 0
        self.restored_assessments = 0
        self.batch_count = 0
        self.batch_size_distribution: dict[int, int] = {}

    def estimate_request(
        self,
        messages: list[BaseMessage],
        *,
        task: InferenceTask | str | None = None,
        posting_count: int = 0,
    ) -> int:
        if task is not None:
            return get_policy(task).estimate(
                messages,
                posting_count,
            )

        # Backward-compatible estimation for existing callers.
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
        *,
        task: InferenceTask | str | None = None,
        posting_count: int = 0,
    ) -> Reservation:
        tokens = self.estimate_request(
            messages,
            task=task,
            posting_count=posting_count,
        )

        logger.info(
            "Inference admission | task=%s | estimated tokens=%s",
            task or "legacy",
            tokens,
        )

        return self.limiter.acquire(tokens)

    def record_usage(
        self,
        reservation: Reservation,
        raw_response: Any,
    ) -> None:
        actual = extract_token_usage(raw_response)

        if actual is None:
            self.requests_without_usage += 1
            return

        self.requests_with_usage += 1
        self.actual_tokens_reported += actual

        reconciled = self.limiter.reconcile(
            reservation,
            actual,
            allow_refund=self.allow_token_refunds,
        )

        if reconciled:
            self.reconciled_requests += 1

        logger.info(
            "Inference usage | reserved=%s | actual=%s | reconciled=%s | refunds=%s",
            reservation.tokens,
            actual,
            reconciled,
            self.allow_token_refunds,
        )

    def register_success(self) -> None:
        self.successful_requests += 1

    def register_failure(self) -> None:
        self.failed_requests += 1

    def register_invocation(self, batch_size: int) -> None:
        """Record one logical model invocation for a batch."""

        if batch_size < 1:
            raise ValueError("Batch size must be positive.")

        self.logical_invocations += 1
        self.batch_count += 1
        self.batch_size_distribution[batch_size] = (
            self.batch_size_distribution.get(batch_size, 0) + 1
        )

    def register_oversized(self, count: int = 1) -> None:
        """Record records that exceeded the task token allowance."""

        if count < 1:
            raise ValueError("Oversized record count must be positive.")

        self.oversized_records += count

    def register_restored(self, count: int = 1) -> None:
        """Record assessments restored from durable checkpoints."""

        if count < 0:
            raise ValueError("Restored assessment count cannot be negative.")

        self.restored_assessments += count

    def register_rate_limit(
        self,
        error: Exception,
        attempt: int,
    ) -> float:
        self.rate_limit_events += 1

        response = getattr(error, "response", None)
        headers = getattr(response, "headers", {})

        delay = parse_retry_after(headers.get("retry-after"))

        if delay is None:
            delay = min(
                60.0 * (2**attempt),
                120.0,
            )

        self.limiter.defer(delay)

        logger.warning(
            "Provider cooldown registered | %.2fs",
            delay,
        )

        return delay

    def statistics(self) -> dict[str, Any]:
        return {
            **self.limiter.statistics(),
            "rate_limit_events": self.rate_limit_events,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "actual_tokens_reported": self.actual_tokens_reported,
            "requests_with_usage": self.requests_with_usage,
            "requests_without_usage": self.requests_without_usage,
            "reconciled_requests": self.reconciled_requests,
            "token_refunds_enabled": self.allow_token_refunds,
            "logical_invocations": self.logical_invocations,
            "oversized_records": self.oversized_records,
            "restored_assessments": self.restored_assessments,
            "batch_count": self.batch_count,
            "batch_size_distribution": dict(
                sorted(self.batch_size_distribution.items()),
            ),
        }
