from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime


class InferenceWaitExceeded(RuntimeError):
    """Required inference delay exceeds the permitted wait."""


class TokenReservationExceeded(ValueError):
    """A single request exceeds the configured token allowance."""


@dataclass(frozen=True, slots=True)
class Reservation:
    timestamp: float
    tokens: int


def estimate_tokens(
    text: str,
    characters_per_token: float = 3.0,
) -> int:
    """Conservatively estimate token consumption.

    This is an approximation, not a model tokenizer.
    """

    if characters_per_token <= 0:
        raise ValueError("characters_per_token must be positive.")

    return max(
        1,
        math.ceil(len(text) / characters_per_token),
    )


def parse_retry_after(
    value: str | None,
    now: datetime | None = None,
) -> float | None:
    """Parse Retry-After seconds or an HTTP-date."""

    if not value:
        return None

    try:
        seconds = float(value)

        if math.isfinite(seconds):
            return max(0.0, seconds)

        return None

    except ValueError:
        pass

    try:
        retry_at = parsedate_to_datetime(value)

        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)

        current = now or datetime.now(UTC)

        return max(
            0.0,
            (retry_at - current).total_seconds(),
        )

    except (
        ValueError,
        TypeError,
        OverflowError,
    ):
        return None


class RateLimiter:
    """Thread-safe, process-local inference admission controller."""

    def __init__(
        self,
        tokens_per_minute: int = 6000,
        requests_per_minute: int = 20,
        max_wait_seconds: float = 120.0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:

        if tokens_per_minute < 1:
            raise ValueError("Token allowance must be positive.")

        if requests_per_minute < 1:
            raise ValueError("Request allowance must be positive.")

        if max_wait_seconds < 0:
            raise ValueError("Maximum wait cannot be negative.")

        self.tokens_per_minute = tokens_per_minute
        self.requests_per_minute = requests_per_minute
        self.max_wait_seconds = max_wait_seconds

        self._clock = clock
        self._sleep = sleeper

        self._reservations: deque[Reservation] = deque()
        self._lock = threading.Lock()

        self._cooldown_until = 0.0

        self._total_requests = 0
        self._total_reserved_tokens = 0
        self._total_wait_seconds = 0.0

    def _prune(self, now: float) -> None:
        while self._reservations:
            oldest = self._reservations[0]

            if now - oldest.timestamp < 60.0:
                break

            self._reservations.popleft()

    def _required_wait(
        self,
        now: float,
        tokens: int,
    ) -> float:

        wait = max(
            0.0,
            self._cooldown_until - now,
        )

        reservations = list(self._reservations)

        if len(reservations) >= self.requests_per_minute:
            index = len(reservations) - self.requests_per_minute

            wait = max(
                wait,
                reservations[index].timestamp + 60.0 - now,
            )

        reserved_tokens = sum(item.tokens for item in reservations)

        if reserved_tokens + tokens > self.tokens_per_minute:
            for item in reservations:
                reserved_tokens -= item.tokens

                if reserved_tokens + tokens <= self.tokens_per_minute:
                    wait = max(
                        wait,
                        item.timestamp + 60.0 - now,
                    )
                    break

        return max(0.0, wait)

    def acquire(
        self,
        estimated_tokens: int,
    ) -> Reservation:
        """Wait until a request can be safely admitted."""

        if estimated_tokens < 1:
            raise ValueError("Estimated tokens must be positive.")

        if estimated_tokens > self.tokens_per_minute:
            raise TokenReservationExceeded(
                "Estimated request exceeds the local minute-level token allowance."
            )

        started_at = self._clock()

        while True:
            with self._lock:
                now = self._clock()

                self._prune(now)

                wait = self._required_wait(
                    now,
                    estimated_tokens,
                )

                if wait <= 0:
                    reservation = Reservation(
                        timestamp=now,
                        tokens=estimated_tokens,
                    )

                    self._reservations.append(reservation)

                    self._total_requests += 1

                    self._total_reserved_tokens += estimated_tokens

                    self._total_wait_seconds += now - started_at

                    return reservation

                elapsed = now - started_at

                if elapsed + wait > self.max_wait_seconds:
                    raise InferenceWaitExceeded(
                        f"Required inference wait "
                        f"({wait:.1f}s) exceeds the "
                        "remaining wait allowance."
                    )

            # Never hold the lock while sleeping.
            self._sleep(wait)

    def defer(
        self,
        seconds: float,
    ) -> None:
        """Register a provider-directed cooldown.

        Long cooldowns are preserved rather than shortened.
        """

        if not math.isfinite(seconds):
            raise ValueError("Cooldown must be finite.")

        with self._lock:
            self._cooldown_until = max(
                self._cooldown_until,
                self._clock() + max(0.0, seconds),
            )

    def reconcile(
        self,
        reservation: Reservation,
        actual_tokens: int,
        *,
        allow_refund: bool = False,
    ) -> bool:
        """
        Reconcile an active reservation with provider usage.

        Downward adjustment is disabled by default because
        provider rate-limit accounting may differ from usage.
        """

        if (
            isinstance(actual_tokens, bool)
            or not isinstance(actual_tokens, int)
            or actual_tokens < 1
        ):
            raise ValueError("Actual tokens must be a positive integer.")

        with self._lock:
            self._prune(self._clock())

            for index, current in enumerate(self._reservations):
                if current is not reservation:
                    continue

                charged_tokens = (
                    actual_tokens
                    if allow_refund
                    else max(current.tokens, actual_tokens)
                )

                self._reservations[index] = Reservation(
                    timestamp=current.timestamp,
                    tokens=charged_tokens,
                )

                return True

            return False

    def statistics(self) -> dict:
        with self._lock:
            now = self._clock()

            self._prune(now)

            return {
                "requests_admitted": (self._total_requests),
                "estimated_tokens_reserved": (self._total_reserved_tokens),
                "total_wait_seconds": round(
                    self._total_wait_seconds,
                    3,
                ),
                "active_window_requests": len(self._reservations),
                "active_window_tokens": sum(item.tokens for item in self._reservations),
                "cooldown_remaining_seconds": round(
                    max(
                        0.0,
                        self._cooldown_until - now,
                    ),
                    3,
                ),
            }
