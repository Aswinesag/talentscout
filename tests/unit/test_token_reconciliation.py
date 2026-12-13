"""Token reconciliation policy tests (Phase 5.2A)."""

from types import SimpleNamespace

from langchain_core.messages import HumanMessage

from talent_scout.config import Settings
from talent_scout.processing.inference_controller import InferenceController
from talent_scout.processing.inference_policy import InferenceTask
from talent_scout.processing.rate_limiter import (
    RateLimiter,
    TokenReservationExceeded,
)


def usage_response(
    total: int,
    output: int = 0,
):
    return SimpleNamespace(
        usage_metadata={
            "input_tokens": total - output,
            "output_tokens": output,
            "total_tokens": total,
        }
    )


def make_controller(
    *,
    mode="conservative",
    margin=0.25,
    min_ratio=0.70,
    real_limiter=True,
):
    settings = Settings(
        inference_reconciliation_mode=mode,
        inference_reconciliation_margin=margin,
        inference_min_charge_ratio=min_ratio,
    )

    if real_limiter:
        limiter = RateLimiter(
            tokens_per_minute=100_000,
            requests_per_minute=100,
            max_wait_seconds=1,
        )

    else:
        limiter = None

    return InferenceController(
        settings=settings,
        limiter=limiter,
    )


def active_window_tokens(controller) -> int:
    return controller.limiter.statistics()["active_window_tokens"]


def test_conservative_mode_is_default():
    controller = make_controller(mode="conservative")

    assert controller.reconciliation_mode == "conservative"
    assert Settings().inference_reconciliation_mode == "conservative"


def test_conservative_never_reduces_reservation():
    controller = make_controller(mode="conservative")

    messages = [HumanMessage(content="payload")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    window_before = active_window_tokens(controller)

    controller.record_usage(reservation, usage_response(50))

    # Conservative accounting keeps at least the original
    # reservation charged in the sliding window.
    assert active_window_tokens(controller) == window_before

    assert controller.actual_tokens_reported == 50
    assert controller.requests_with_usage == 1


def test_buffered_respects_safety_margin():
    import math

    controller = make_controller(mode="buffered_actual", margin=0.25)

    messages = [HumanMessage(content="payload")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    actual = reservation.tokens

    controller.record_usage(reservation, usage_response(actual))

    controller.authorize_reconciliation(reservation)

    # With actual usage equal to the reservation the effective
    # charge is actual usage plus the configured safety margin.
    expected = max(
        math.ceil(actual * 1.25),
        math.ceil(reservation.tokens * 0.70),
        actual,
    )

    assert active_window_tokens(controller) == expected


def test_minimum_charge_ratio_enforced():
    controller = make_controller(mode="buffered_actual", min_ratio=0.70)

    messages = [HumanMessage(content="payload")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    reserved = reservation.tokens

    controller.record_usage(reservation, usage_response(10))

    controller.authorize_reconciliation(reservation)

    # Effective charge: max(ceil(10*1.25)=13, ceil(reserved*0.70)).
    assert active_window_tokens(controller) == max(
        13,
        -(-reserved * 70 // 100),
    )


def test_actual_usage_above_reservation_increases_charge():
    import math

    controller = make_controller(mode="buffered_actual")

    messages = [HumanMessage(content="payload")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    actual = reservation.tokens * 3

    controller.record_usage(reservation, usage_response(actual))

    controller.authorize_reconciliation(reservation)

    # Actual usage above the reservation is charged fully,
    # including the configured safety margin.
    assert active_window_tokens(controller) == math.ceil(actual * 1.25)


def test_missing_usage_produces_no_refund():
    controller = make_controller(mode="buffered_actual")

    messages = [HumanMessage(content="payload")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    window_before = active_window_tokens(controller)

    controller.record_usage(reservation, SimpleNamespace())

    assert controller.requests_without_usage == 1
    assert controller.requests_with_usage == 0

    # Missing metadata never authorizes downward reconciliation.
    assert controller.authorize_reconciliation(reservation) is False

    assert active_window_tokens(controller) == window_before


def test_malformed_response_does_not_produce_refund():
    controller = make_controller(mode="buffered_actual")

    messages = [HumanMessage(content="payload")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    window_before = active_window_tokens(controller)

    controller.record_usage(reservation, usage_response(100))

    # Semantic validation failed: reconciliation is rejected and
    # conservative accounting is retained.
    controller.reject_reconciliation(reservation)

    assert active_window_tokens(controller) == window_before
    assert controller.reconciled_requests == 1


def test_duplicate_reconciliation_creates_no_extra_capacity():
    import math

    controller = make_controller(mode="buffered_actual")

    messages = [HumanMessage(content="payload")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    actual = 400

    controller.record_usage(reservation, usage_response(actual))

    effective = max(
        math.ceil(actual * 1.25),
        math.ceil(reservation.tokens * 0.70),
        actual,
    )

    assert controller.authorize_reconciliation(reservation) is True

    window_after_first = active_window_tokens(controller)

    assert window_after_first == effective

    assert controller.authorize_reconciliation(reservation) is False

    # Only one reconciliation was applied; the window is not
    # reduced a second time.
    assert active_window_tokens(controller) == window_after_first
    assert controller.reconciled_requests == 1


def test_expired_reservation_is_handled_safely():
    controller = make_controller(mode="buffered_actual")

    messages = [HumanMessage(content="payload")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    controller.limiter._reservations.clear()

    controller.record_usage(reservation, usage_response(400))

    # Expired reservations cannot grant window capacity.
    assert controller.authorize_reconciliation(reservation) is False


def test_rate_limit_event_disables_buffered_reconciliation():
    controller = make_controller(mode="buffered_actual")

    error = SimpleNamespace(response=SimpleNamespace(headers={"retry-after": "1"}))

    controller.register_rate_limit(error, attempt=0, task=InferenceTask.RELEVANCE)

    assert controller.buffered_reconciliation_enabled is False

    messages = [HumanMessage(content="payload")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    controller.record_usage(reservation, usage_response(10))

    window_before = active_window_tokens(controller)

    # The reservation falls back to conservative accounting
    # (never below the original reservation) and no downward
    # reconciliation is applied.
    controller.authorize_reconciliation(reservation)

    assert active_window_tokens(controller) == window_before


def test_rpm_and_tpm_bounds_remain_enforced():
    limiter = RateLimiter(
        tokens_per_minute=100,
        requests_per_minute=10,
        max_wait_seconds=1,
    )

    controller = InferenceController(
        settings=Settings(),
        limiter=limiter,
    )

    messages = [HumanMessage(content="payload")]

    try:
        controller.acquire(messages, task=InferenceTask.RELEVANCE)
        controller.acquire(messages, task=InferenceTask.RELEVANCE)
        controller.acquire(messages, task=InferenceTask.RELEVANCE)
    except TokenReservationExceeded:
        pass
    else:
        raise AssertionError("Token-per-minute bound was not enforced.")
