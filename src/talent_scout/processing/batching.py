import json
from collections.abc import Callable, Iterable, Iterator
from typing import TypeVar

T = TypeVar("T")


def payload_size(payload: dict) -> int:
    return len(
        json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )


def build_batches(
    items: Iterable[T],
    serializer: Callable[[T], dict],
    max_items: int,
    max_characters: int,
) -> Iterator[list[T]]:
    """Create bounded batches without dropping records."""

    if max_items < 1:
        raise ValueError("max_items must be positive.")

    if max_characters < 1:
        raise ValueError("max_characters must be positive.")

    batch: list[T] = []
    current_size = 0

    for item in items:
        item_size = payload_size(serializer(item))

        exceeds_count = len(batch) >= max_items

        exceeds_size = current_size + item_size > max_characters

        if batch and (exceeds_count or exceeds_size):
            yield batch

            batch = []
            current_size = 0

        batch.append(item)
        current_size += item_size

        # An oversized individual item is isolated
        # instead of being silently discarded.
        if current_size >= max_characters:
            yield batch

            batch = []
            current_size = 0

    if batch:
        yield batch
