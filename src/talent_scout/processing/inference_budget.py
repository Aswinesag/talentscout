from collections.abc import Callable
from dataclasses import dataclass


class InferenceBudgetExhausted(RuntimeError):
    """The allocated model invocation budget is exhausted."""


@dataclass(slots=True)
class InferenceBudget:
    max_calls: int
    used_calls: int = 0
    halted_reason: str | None = None
    durable_reserve: Callable[[], None] | None = None

    def __post_init__(self) -> None:
        if self.max_calls < 1:
            raise ValueError("Inference budget must be positive.")

        if not 0 <= self.used_calls <= self.max_calls:
            raise ValueError("Invalid initial inference usage.")

    @property
    def remaining_calls(self) -> int:
        return max(
            0,
            self.max_calls - self.used_calls,
        )

    @property
    def available(self) -> bool:
        return self.remaining_calls > 0 and self.halted_reason is None

    def consume(self) -> None:
        """Count one provider invocation before it executes.

        When a durable reservation hook is configured, the
        reservation is persisted first. A persistence failure
        or exhausted durable budget raises before the local
        counter advances, so no provider request can execute
        without an accounted reservation.
        """

        if not self.available:
            raise InferenceBudgetExhausted(
                self.halted_reason or "Inference budget exhausted."
            )

        if self.durable_reserve is not None:
            self.durable_reserve()

        self.used_calls += 1

    def halt(self, reason: str) -> None:
        self.halted_reason = reason

    def as_dict(self) -> dict:
        return {
            "max_calls": self.max_calls,
            "used_calls": self.used_calls,
            "remaining_calls": self.remaining_calls,
            "halted_reason": self.halted_reason,
        }
