from typing import Literal

import pytest
from pydantic import BaseModel

from talent_scout.processing.durable_assessments import (
    CheckpointMismatchError,
    DurableAssessmentStore,
)


class Assessment(BaseModel):
    posting_id: str

    execution_status: Literal[
        "completed",
        "failed",
        "pending",
    ]


def create_store(
    tmp_path,
    *,
    prompt="Assess postings.",
    model_name="test-model",
):
    return DurableAssessmentStore(
        tmp_path / "checkpoint.json",
        Assessment,
        task="skills",
        policy_version="5.1",
        model_name=model_name,
        prompt=prompt,
        request_context={
            "role": "Data Analyst",
        },
        posting_payloads={
            "a": {"title": "Data Analyst"},
            "b": {"title": "Senior Data Analyst"},
        },
    )


def test_checkpoint_restore(tmp_path):
    store = create_store(tmp_path)

    store.update(
        [
            Assessment(
                posting_id="a",
                execution_status="completed",
            )
        ]
    )

    restored = create_store(tmp_path)

    assert restored.restore() == 1
    assert restored.pending_ids() == {"b"}


def test_incomplete_assessments_not_cached(tmp_path):
    store = create_store(tmp_path)

    store.update(
        [
            Assessment(
                posting_id="a",
                execution_status="failed",
            )
        ]
    )

    assert store.pending_ids() == {"a", "b"}


def test_prompt_change_invalidates_cache(tmp_path):
    store = create_store(tmp_path)
    store.persist()

    changed = create_store(
        tmp_path,
        prompt="Updated prompt.",
    )

    with pytest.raises(CheckpointMismatchError):
        changed.restore()


def test_model_change_invalidates_cache(tmp_path):
    store = create_store(tmp_path)
    store.persist()

    changed = create_store(
        tmp_path,
        model_name="different-model",
    )

    with pytest.raises(CheckpointMismatchError):
        changed.restore()


def test_call_reservation_survives_restart(tmp_path):
    store = create_store(tmp_path)

    store.reserve_call(max_calls=2)

    restored = create_store(tmp_path)
    restored.restore()

    assert restored.calls_reserved == 1


def test_persistent_budget_exhaustion(tmp_path):
    store = create_store(tmp_path)

    store.reserve_call(max_calls=1)

    restored = create_store(tmp_path)
    restored.restore()

    with pytest.raises(RuntimeError):
        restored.reserve_call(max_calls=1)


def test_unexpected_posting_rejected(tmp_path):
    store = create_store(tmp_path)

    with pytest.raises(ValueError):
        store.update(
            [
                Assessment(
                    posting_id="unexpected",
                    execution_status="completed",
                )
            ]
        )


def test_duplicate_checkpoint_update_rejected(tmp_path):
    store = create_store(tmp_path)

    item = Assessment(
        posting_id="a",
        execution_status="completed",
    )

    with pytest.raises(ValueError):
        store.update([item, item])
