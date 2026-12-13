from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

from talent_scout.processing.adaptive_batching import (
    PlannedBatch,
    plan_adaptive_batches,
)
from talent_scout.processing.inference_controller import (
    InferenceController,
)
from talent_scout.processing.inference_policy import (
    InferenceTask,
    get_policy,
)


def build_inference_batches[T](
    items: Iterable[T],
    build_messages: Callable[[list[T]], list],
    controller: InferenceController,
    *,
    task: InferenceTask,
    max_items: int | None = None,
) -> Iterator[PlannedBatch[T]]:
    policy = get_policy(task)

    item_limit = policy.max_batch_items

    if max_items is not None:
        if max_items < 1:
            raise ValueError("max_items must be positive.")

        item_limit = min(item_limit, max_items)

    def estimate(batch: list[T]) -> int:
        return controller.estimate_request(
            build_messages(batch),
            task=task,
            posting_count=len(batch),
        )

    yield from plan_adaptive_batches(
        items,
        estimate,
        max_items=item_limit,
        token_budget=controller.limiter.tokens_per_minute,
    )
