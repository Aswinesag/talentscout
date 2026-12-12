import pytest

from talent_scout.processing.batching import (
    build_batches,
)
from talent_scout.processing.inference_budget import (
    InferenceBudget,
    InferenceBudgetExhausted,
)


def test_budget_consumption():
    budget = InferenceBudget(max_calls=3)

    budget.consume()

    assert budget.used_calls == 1
    assert budget.remaining_calls == 2


def test_budget_exhaustion():
    budget = InferenceBudget(max_calls=1)

    budget.consume()

    assert not budget.available

    with pytest.raises(InferenceBudgetExhausted):
        budget.consume()


def test_budget_halt():
    budget = InferenceBudget(max_calls=10)

    budget.halt("Provider unavailable")

    assert not budget.available

    with pytest.raises(InferenceBudgetExhausted):
        budget.consume()


def test_budget_restored_from_state():
    budget = InferenceBudget(
        max_calls=10,
        used_calls=7,
    )

    assert budget.remaining_calls == 3


def test_invalid_budget():
    with pytest.raises(ValueError):
        InferenceBudget(max_calls=0)


def test_invalid_initial_usage():
    with pytest.raises(ValueError):
        InferenceBudget(
            max_calls=5,
            used_calls=6,
        )


def test_batch_count_limit():
    batches = list(
        build_batches(
            items=range(11),
            serializer=lambda value: {"value": value},
            max_items=5,
            max_characters=10000,
        )
    )

    assert [len(batch) for batch in batches] == [5, 5, 1]


def test_batch_character_limit():
    batches = list(
        build_batches(
            items=["x" * 100] * 3,
            serializer=lambda value: {"text": value},
            max_items=10,
            max_characters=150,
        )
    )

    assert len(batches) == 3


def test_oversized_record_not_dropped():
    items = [
        "small",
        "x" * 1000,
        "another",
    ]

    batches = list(
        build_batches(
            items=items,
            serializer=lambda value: {"text": value},
            max_items=5,
            max_characters=100,
        )
    )

    flattened = [item for batch in batches for item in batch]

    assert flattened == items


def test_empty_batches():
    assert (
        list(
            build_batches(
                items=[],
                serializer=lambda value: {"value": value},
                max_items=5,
                max_characters=1000,
            )
        )
        == []
    )
