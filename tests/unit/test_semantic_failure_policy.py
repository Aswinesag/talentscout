"""Semantic failure classification tests (Phase 5.2D)."""

import httpx
from groq import AuthenticationError

from talent_scout.processing.failure_policy import (
    FailureAction,
    classify_failure,
)
from talent_scout.processing.rate_limiter import (
    TokenReservationExceeded,
)
from talent_scout.processing.semantic_failures import (
    PostingIdentityMismatchError,
    RequirementCoverageError,
    SemanticResponseValidationError,
)
from talent_scout.processing.structured_inference import StructuredResponseError


def classify(error: Exception, *, batch_size=2, attempt=0, max_attempts=2):
    return classify_failure(
        error,
        batch_size=batch_size,
        attempt=attempt,
        max_attempts=max_attempts,
    )


def test_semantic_failures_inherit_from_value_error():
    for error_type in (
        SemanticResponseValidationError,
        PostingIdentityMismatchError,
        RequirementCoverageError,
    ):
        error = error_type("message")

        assert isinstance(error, ValueError)


def test_semantic_failure_is_recoverable_within_bounds():
    decision = classify(PostingIdentityMismatchError("bad ids"))

    assert decision.reason == "semantic_response_validation_failure"
    assert decision.action is FailureAction.REPAIR
    assert decision.retryable is True


def test_semantic_failure_splits_when_attempts_exhausted():
    decision = classify(
        RequirementCoverageError("missing requirements"),
        attempt=1,
        max_attempts=2,
    )

    assert decision.action is FailureAction.SPLIT
    assert decision.retryable is True


def test_semantic_failure_halts_single_record_when_exhausted():
    decision = classify(
        PostingIdentityMismatchError("bad ids"),
        batch_size=1,
        attempt=1,
        max_attempts=2,
    )

    assert decision.action is FailureAction.HALT


def test_unexpected_internal_failure_is_not_transient_provider_failure():
    decision = classify(ValueError("programming error"))

    assert decision.reason == "unexpected_internal_failure"
    assert decision.action is FailureAction.HALT
    assert decision.retryable is False


def test_authentication_failure_halts():
    request = httpx.Request("POST", "https://api.example.com")

    decision = classify(
        AuthenticationError(
            message="bad key",
            response=httpx.Response(401, request=request),
            body=None,
        )
    )

    assert decision.action is FailureAction.HALT
    assert decision.reason == "provider_authentication_failure"


def test_oversized_batch_splits_safely():
    decision = classify(
        TokenReservationExceeded("too large"),
        batch_size=3,
    )

    assert decision.action is FailureAction.SPLIT
    assert decision.retryable is True


def test_structured_parsing_failure_repairs_first():
    decision = classify(StructuredResponseError("unparseable"))

    assert decision.action is FailureAction.REPAIR
    assert decision.reason == "invalid_structured_response"


def test_checkpoint_persistence_failure_aborts_before_invocation():
    decision = classify(OSError("disk full"))

    assert decision.action is FailureAction.HALT
    assert decision.reason == "checkpoint_persistence_failure"
    assert decision.retryable is False
