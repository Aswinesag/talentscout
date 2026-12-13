from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    PermissionDeniedError,
    RateLimitError,
)
from pydantic import ValidationError

from talent_scout.processing.rate_limiter import (
    InferenceWaitExceeded,
    TokenReservationExceeded,
)
from talent_scout.processing.semantic_failures import (
    SemanticResponseValidationError,
)
from talent_scout.processing.structured_inference import (
    StructuredResponseError,
)


class FailureAction(StrEnum):
    RETRY = "retry"
    SPLIT = "split"
    HALT = "halt"
    REPAIR = "repair"


@dataclass(frozen=True, slots=True)
class FailureDecision:
    action: FailureAction
    reason: str
    retryable: bool


def classify_failure(
    error: Exception,
    *,
    batch_size: int,
    attempt: int,
    max_attempts: int,
) -> FailureDecision:
    if batch_size < 1:
        raise ValueError("Invalid batch size.")

    if max_attempts < 1 or attempt < 0:
        raise ValueError("Invalid retry configuration.")

    retry_available = attempt + 1 < max_attempts

    if isinstance(
        error,
        (AuthenticationError, PermissionDeniedError),
    ):
        return FailureDecision(
            FailureAction.HALT,
            "provider_authentication_failure",
            False,
        )

    if isinstance(error, InferenceWaitExceeded):
        return FailureDecision(
            FailureAction.HALT,
            "inference_wait_budget_exhausted",
            False,
        )

    if isinstance(error, TokenReservationExceeded):
        return FailureDecision(
            FailureAction.SPLIT if batch_size > 1 else FailureAction.HALT,
            "request_token_budget_exceeded",
            batch_size > 1,
        )

    if isinstance(error, RateLimitError):
        return FailureDecision(
            FailureAction.RETRY if retry_available else FailureAction.HALT,
            "provider_rate_limit",
            retry_available,
        )

    if isinstance(
        error,
        (APITimeoutError, APIConnectionError),
    ):
        return FailureDecision(
            FailureAction.RETRY if retry_available else FailureAction.HALT,
            "provider_transport_failure",
            retry_available,
        )

    if isinstance(error, APIStatusError):
        status = error.status_code

        if status in {400, 413, 422}:
            return FailureDecision(
                FailureAction.SPLIT if batch_size > 1 else FailureAction.HALT,
                "provider_request_rejected",
                batch_size > 1,
            )

        if status in {408, 409} or status >= 500:
            return FailureDecision(
                FailureAction.RETRY if retry_available else FailureAction.HALT,
                "provider_temporary_failure",
                retry_available,
            )

        return FailureDecision(
            FailureAction.HALT,
            "provider_nonrecoverable_failure",
            False,
        )

    if isinstance(
        error,
        (ValidationError, StructuredResponseError),
    ):
        if retry_available:
            return FailureDecision(
                FailureAction.REPAIR,
                "invalid_structured_response",
                True,
            )

        return FailureDecision(
            FailureAction.SPLIT if batch_size > 1 else FailureAction.HALT,
            "structured_response_attempts_exhausted",
            batch_size > 1,
        )

    if isinstance(error, SemanticResponseValidationError):
        # The response parsed but failed semantic validation:
        # bounded repair, retry or splitting may recover it.
        if retry_available:
            return FailureDecision(
                FailureAction.REPAIR,
                "semantic_response_validation_failure",
                True,
            )

        return FailureDecision(
            FailureAction.SPLIT if batch_size > 1 else FailureAction.HALT,
            "semantic_validation_attempts_exhausted",
            batch_size > 1,
        )

    if isinstance(error, OSError):
        # Checkpoint persistence failures must abort before any
        # provider invocation proceeds unaccounted.
        return FailureDecision(
            FailureAction.HALT,
            "checkpoint_persistence_failure",
            False,
        )

    return FailureDecision(
        FailureAction.HALT,
        "unexpected_internal_failure",
        False,
    )
