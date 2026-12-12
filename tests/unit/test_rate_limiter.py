from datetime import UTC, datetime

import pytest

from talent_scout.processing.rate_limiter import (
    InferenceWaitExceeded,
    RateLimiter,
    TokenReservationExceeded,
    estimate_tokens,
    parse_retry_after,
)


class FakeClock:
    def __init__(self):
        self.current = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.current

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.current += seconds


def make_limiter(
    clock,
    tokens=6000,
    requests=20,
    max_wait=120,
):
    return RateLimiter(
        tokens_per_minute=tokens,
        requests_per_minute=requests,
        max_wait_seconds=max_wait,
        clock=clock.monotonic,
        sleeper=clock.sleep,
    )


def test_first_request_admitted_immediately():
    clock = FakeClock()
    limiter = make_limiter(clock)

    limiter.acquire(2000)

    assert clock.sleeps == []
    assert limiter.statistics()["requests_admitted"] == 1


def test_token_window_enforced():
    clock = FakeClock()
    limiter = make_limiter(clock)

    limiter.acquire(4000)
    limiter.acquire(3000)

    assert clock.current == 60.0


def test_request_window_enforced():
    clock = FakeClock()

    limiter = make_limiter(
        clock,
        requests=2,
    )

    limiter.acquire(100)
    limiter.acquire(100)
    limiter.acquire(100)

    assert clock.current == 60.0


def test_token_allowance_boundary():
    clock = FakeClock()
    limiter = make_limiter(clock)

    limiter.acquire(3000)
    limiter.acquire(3000)

    assert clock.current == 0.0


def test_oversized_request_rejected():
    clock = FakeClock()
    limiter = make_limiter(clock)

    with pytest.raises(TokenReservationExceeded):
        limiter.acquire(6001)


def test_provider_cooldown_respected():
    clock = FakeClock()
    limiter = make_limiter(clock)

    limiter.defer(45)
    limiter.acquire(100)

    assert clock.current == 45.0


def test_long_cooldown_not_shortened():
    clock = FakeClock()
    limiter = make_limiter(clock)

    limiter.defer(180)

    with pytest.raises(InferenceWaitExceeded):
        limiter.acquire(100)

    assert clock.current == 0.0

    assert limiter.statistics()["cooldown_remaining_seconds"] == 180.0


def test_existing_cooldown_not_reduced():
    clock = FakeClock()
    limiter = make_limiter(clock)

    limiter.defer(90)
    limiter.defer(10)

    assert limiter.statistics()["cooldown_remaining_seconds"] == 90.0


def test_wait_budget_enforced():
    clock = FakeClock()

    limiter = make_limiter(
        clock,
        max_wait=20,
    )

    limiter.acquire(5000)

    with pytest.raises(InferenceWaitExceeded):
        limiter.acquire(5000)


def test_expired_reservations_removed():
    clock = FakeClock()
    limiter = make_limiter(clock)

    limiter.acquire(4000)

    clock.sleep(61)

    assert limiter.statistics()["active_window_tokens"] == 0


def test_numeric_retry_after():
    assert parse_retry_after("75") == 75.0


def test_http_date_retry_after():
    now = datetime(
        2026,
        12,
        13,
        0,
        0,
        0,
        tzinfo=UTC,
    )

    assert (
        parse_retry_after(
            "Sun, 13 Dec 2026 00:02:00 GMT",
            now=now,
        )
        == 120.0
    )


@pytest.mark.parametrize(
    "value",
    [None, "", "invalid", "nan", "inf"],
)
def test_invalid_retry_after(value):
    assert parse_retry_after(value) is None


def test_negative_retry_after():
    assert parse_retry_after("-5") == 0.0


def test_token_estimation():
    assert estimate_tokens("a" * 300) == 100


def test_invalid_token_estimation_ratio():
    with pytest.raises(ValueError):
        estimate_tokens(
            "test",
            characters_per_token=0,
        )


def test_statistics():
    clock = FakeClock()
    limiter = make_limiter(clock)

    limiter.acquire(4000)
    limiter.acquire(4000)

    stats = limiter.statistics()

    assert stats["requests_admitted"] == 2
    assert stats["estimated_tokens_reserved"] == 8000
    assert stats["total_wait_seconds"] == 60.0
    assert stats["active_window_tokens"] == 4000
