from types import SimpleNamespace

import pytest

from talent_scout.processing.adaptive_batching import (
    plan_adaptive_batches,
)
from talent_scout.processing.failure_policy import (
    FailureAction,
    classify_failure,
)
from talent_scout.processing.inference_controller import (
    extract_token_usage,
)
from talent_scout.processing.rate_limiter import (
    RateLimiter,
    TokenReservationExceeded,
)


@pytest.mark.parametrize("count", [1, 20, 200, 250, 400])
def test_batching_preserves_all_records(count):
    records = list(range(count))

    batches = list(
        plan_adaptive_batches(
            records,
            lambda items: 1000 + len(items) * 700,
            max_items=6,
            token_budget=5000,
        )
    )

    flattened = [item for batch in batches for item in batch.items]

    assert flattened == records

    assert all(batch.estimated_tokens <= 5000 for batch in batches)


def test_oversized_record_is_preserved():
    batches = list(
        plan_adaptive_batches(
            [100, 9000, 200],
            sum,
            max_items=6,
            token_budget=7000,
        )
    )

    assert len(batches) == 3
    assert batches[1].items == (9000,)
    assert batches[1].oversized


def test_empty_batch_input():
    assert (
        list(
            plan_adaptive_batches(
                [],
                lambda items: 1000,
                max_items=6,
                token_budget=7000,
            )
        )
        == []
    )


def test_batch_count_limit():
    batches = list(
        plan_adaptive_batches(
            range(20),
            lambda items: 1000,
            max_items=3,
            token_budget=7000,
        )
    )

    assert all(len(batch.items) <= 3 for batch in batches)


def test_usage_metadata():
    response = SimpleNamespace(
        usage_metadata={
            "total_tokens": 2200,
        }
    )

    assert extract_token_usage(response) == 2200


def test_provider_usage_metadata():
    response = SimpleNamespace(
        response_metadata={
            "token_usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 500,
            }
        }
    )

    assert extract_token_usage(response) == 1500


def test_missing_usage():
    assert extract_token_usage(object()) is None


def test_invalid_usage():
    response = SimpleNamespace(
        usage_metadata={
            "total_tokens": -100,
        }
    )

    assert extract_token_usage(response) is None


def test_refunds_disabled_by_default():
    limiter = RateLimiter()

    reservation = limiter.acquire(4000)

    limiter.reconcile(
        reservation,
        1500,
    )

    assert limiter.statistics()["active_window_tokens"] == 4000


def test_explicit_token_refund():
    limiter = RateLimiter()

    reservation = limiter.acquire(4000)

    limiter.reconcile(
        reservation,
        1500,
        allow_refund=True,
    )

    assert limiter.statistics()["active_window_tokens"] == 1500


def test_underestimated_usage_increases_charge():
    limiter = RateLimiter()

    reservation = limiter.acquire(2000)

    limiter.reconcile(
        reservation,
        3000,
    )

    assert limiter.statistics()["active_window_tokens"] == 3000


def test_oversized_batch_failure_splits():
    decision = classify_failure(
        TokenReservationExceeded("Oversized"),
        batch_size=3,
        attempt=0,
        max_attempts=2,
    )

    assert decision.action == FailureAction.SPLIT


def test_oversized_single_record_halts():
    decision = classify_failure(
        TokenReservationExceeded("Oversized"),
        batch_size=1,
        attempt=0,
        max_attempts=2,
    )

    assert decision.action == FailureAction.HALT


def test_internal_error_not_retried():
    decision = classify_failure(
        RuntimeError("Internal failure"),
        batch_size=3,
        attempt=0,
        max_attempts=2,
    )

    assert decision.action == FailureAction.HALT
