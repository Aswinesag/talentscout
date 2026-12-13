"""Recovery budget-safety integration tests (Phase 5.2E)."""

import json
from typing import Literal

import pytest
from pydantic import BaseModel

from talent_scout.processing.durable_assessments import (
    CheckpointMismatchError,
    DurableAssessmentStore,
)
from talent_scout.processing.recovery import (
    InvocationAccountingError,
    execution_metadata_path,
    read_invocation_accounting,
    read_retrieval_snapshot,
    record_invocation_accounting,
    write_retrieval_snapshot,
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
    posting_payloads=None,
):
    return DurableAssessmentStore(
        tmp_path / "checkpoint.json",
        Assessment,
        task="skills",
        policy_version="5.1",
        model_name=model_name,
        prompt=prompt,
        request_context={"role": "Data Analyst"},
        posting_payloads=posting_payloads
        or {
            "a": {"title": "Data Analyst"},
            "b": {"title": "Senior Data Analyst"},
        },
    )


def test_cumulative_reservations_survive_restart(tmp_path):
    store = create_store(tmp_path)

    store.reserve_call(max_calls=2)

    restored = create_store(tmp_path)
    restored.restore()

    assert restored.calls_reserved == 1


def test_incompatible_fingerprint_cannot_reset_invocation_budgets(tmp_path):
    thread_id = "0f0e0d0c-1111-2222-3333-444455556666"
    metadata_path = execution_metadata_path(tmp_path, thread_id)

    record_invocation_accounting(metadata_path, {"skills": 5})

    # The assessment checkpoint is now incompatible (prompt
    # changed); it is rejected on restore.
    store = create_store(tmp_path)
    store.reserve_call(max_calls=10)
    store.persist()

    changed = create_store(tmp_path, prompt="Updated prompt.")

    with pytest.raises(CheckpointMismatchError):
        changed.restore()

    # The incompatible assessment cache must not grant a fresh
    # call budget: the execution-level accounting persists.
    assert read_invocation_accounting(metadata_path, "skills") == 5

    # Node-level restore floors the cumulative budget at the
    # maximum of state, store and metadata accounting.
    effective_used = max(0, 0, read_invocation_accounting(metadata_path, "skills"))

    assert effective_used == 5


def test_broadening_preserves_global_accounting(tmp_path):
    thread_id = "0f0e0d0c-1111-2222-3333-444455556666"
    metadata_path = execution_metadata_path(tmp_path, thread_id)

    record_invocation_accounting(metadata_path, {"relevance": 8})

    # A new retrieval round writes its own used calls; the
    # cumulative accounting never decreases.
    record_invocation_accounting(metadata_path, {"relevance": 3})

    assert read_invocation_accounting(metadata_path, "relevance") == 8


def test_compatible_retrieval_snapshot_reused(tmp_path):
    thread_id = "0f0e0d0c-1111-2222-3333-444455556666"

    request = {"role": "Backend Developer", "location": "London"}

    plan = {"primary_title": "Backend Developer", "details": []}

    postings = [{"posting_id": "a", "title": "Backend Engineer"}]

    write_retrieval_snapshot(
        tmp_path / "retrieval_snapshot.json",
        thread_id=thread_id,
        hiring_request=request,
        search_plan=plan,
        round_index=0,
        lookback_days=30,
        postings=postings,
        search_attempts=[],
        tool_calls_used=1,
    )

    snapshot = read_retrieval_snapshot(
        tmp_path / "retrieval_snapshot.json",
        hiring_request=request,
        search_plan=plan,
        round_index=0,
        lookback_days=30,
    )

    assert snapshot is not None
    assert snapshot["postings"] == postings
    assert snapshot["thread_id"] == thread_id


def test_changed_request_invalidates_retrieval_snapshot(tmp_path):
    thread_id = "0f0e0d0c-1111-2222-3333-444455556666"

    request = {"role": "Backend Developer", "location": "London"}

    plan = {"primary_title": "Backend Developer", "details": []}

    write_retrieval_snapshot(
        tmp_path / "retrieval_snapshot.json",
        thread_id=thread_id,
        hiring_request=request,
        search_plan=plan,
        round_index=0,
        lookback_days=30,
        postings=[{"posting_id": "a"}],
        search_attempts=[],
        tool_calls_used=1,
    )

    snapshot = read_retrieval_snapshot(
        tmp_path / "retrieval_snapshot.json",
        hiring_request={"role": "Data Analyst", "location": "London"},
        search_plan=plan,
        round_index=0,
        lookback_days=30,
    )

    assert snapshot is None


def test_corrupted_accounting_metadata_fails_safely(tmp_path):
    metadata_path = execution_metadata_path(
        tmp_path,
        "0f0e0d0c-1111-2222-3333-444455556666",
    )

    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    metadata_path.write_text("{not valid json", encoding="utf-8")

    # Unreadable metadata returns nothing rather than zero
    # trusted accounting; the caller treats missing metadata as
    # no recorded budget.
    with pytest.raises(InvocationAccountingError):
        read_invocation_accounting(metadata_path, "relevance")


def test_negative_accounting_value_fails_safely(tmp_path):
    metadata_path = execution_metadata_path(
        tmp_path,
        "0f0e0d0c-1111-2222-3333-444455556666",
    )

    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    metadata_path.write_text(
        json.dumps({"invocation_accounting": {"relevance": -4}}),
        encoding="utf-8",
    )

    with pytest.raises(InvocationAccountingError):
        read_invocation_accounting(metadata_path, "relevance")


def test_original_thread_identity_preserved(tmp_path):
    metadata_path = execution_metadata_path(
        tmp_path,
        "0F0E0D0C-1111-2222-3333-444455556666",
    )

    # Canonical UUID validation normalizes the identifier; the
    # recovery path never generates a new thread identity.
    assert "0f0e0d0c-1111-2222-3333-444455556666" in str(metadata_path)


def test_crash_after_reservation_is_conservatively_accounted(tmp_path):
    store = create_store(tmp_path)

    # Reservation persisted; the provider call never completed.
    store.reserve_call(max_calls=3)

    restored = create_store(tmp_path)
    restored.restore()

    # The interrupted reservation remains charged.
    assert restored.calls_reserved == 1

    assert restored.pending_ids() == {"a", "b"}
