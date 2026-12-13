from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PlannedBatch[T]:
    items: tuple[T, ...]
    estimated_tokens: int
    oversized: bool = False


def plan_adaptive_batches[T](
    items: Iterable[T],
    estimate_batch: Callable[[list[T]], int],
    *,
    max_items: int,
    token_budget: int,
) -> Iterator[PlannedBatch[T]]:
    """
    Partition records without dropping or duplicating them.

    Oversized individual records are explicitly identified
    so the caller can record an unresolved assessment.
    """

    if max_items < 1:
        raise ValueError("max_items must be positive.")

    if token_budget < 1:
        raise ValueError("token_budget must be positive.")

    current: list[T] = []
    current_tokens = 0

    def estimate(candidate: list[T]) -> int:
        tokens = estimate_batch(candidate)

        if tokens < 1:
            raise ValueError("Token estimator returned an invalid value.")

        return tokens

    for item in items:
        if len(current) >= max_items:
            yield PlannedBatch(
                items=tuple(current),
                estimated_tokens=current_tokens,
            )

            current = []
            current_tokens = 0

        candidate = [*current, item]
        candidate_tokens = estimate(candidate)

        if candidate_tokens <= token_budget:
            current = candidate
            current_tokens = candidate_tokens
            continue

        if current:
            yield PlannedBatch(
                items=tuple(current),
                estimated_tokens=current_tokens,
            )

            current = []
            current_tokens = 0

        single_tokens = estimate([item])

        if single_tokens > token_budget:
            yield PlannedBatch(
                items=(item,),
                estimated_tokens=single_tokens,
                oversized=True,
            )
        else:
            current = [item]
            current_tokens = single_tokens

    if current:
        yield PlannedBatch(
            items=tuple(current),
            estimated_tokens=current_tokens,
        )
