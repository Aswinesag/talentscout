import json

import pytest

from talent_scout.processing.persistence import (
    atomic_write_json,
)
from talent_scout.processing.replay_checkpoint import (
    ReplayCheckpoint,
    fingerprint_payload,
)
from talent_scout.schemas.retrieval import (
    RelevanceDecision,
)


def make_decision(
    posting_id,
    status="completed",
):
    return RelevanceDecision(
        posting_id=posting_id,
        verdict="uncertain",
        reason="Test fixture.",
        policy_version="2.1",
        execution_status=status,
    )


def test_atomic_json_write(tmp_path):
    path = tmp_path / "data.json"

    atomic_write_json(path, {"value": 1})

    assert json.loads(path.read_text(encoding="utf-8")) == {"value": 1}


def test_atomic_json_replace(tmp_path):
    path = tmp_path / "data.json"

    atomic_write_json(path, {"value": 1})
    atomic_write_json(path, {"value": 2})

    assert json.loads(path.read_text(encoding="utf-8")) == {"value": 2}


def test_failed_serialization_preserves_old_file(tmp_path):
    path = tmp_path / "data.json"

    atomic_write_json(path, {"value": 1})

    with pytest.raises(TypeError):
        atomic_write_json(
            path,
            {"value": object()},
        )

    assert json.loads(path.read_text(encoding="utf-8")) == {"value": 1}

    assert len(list(tmp_path.iterdir())) == 1


def test_fingerprint_stable():
    assert fingerprint_payload({"a": 1, "b": 2}) == fingerprint_payload(
        {"b": 2, "a": 1}
    )


def test_fingerprint_changes_with_input():
    assert fingerprint_payload({"model": "model-a"}) != fingerprint_payload(
        {"model": "model-b"}
    )


def test_checkpoint_created(tmp_path):
    path = tmp_path / "checkpoint.json"

    ReplayCheckpoint(
        path,
        fingerprint="test",
    )

    assert path.exists()


def test_checkpoint_restores_completed(tmp_path):
    path = tmp_path / "checkpoint.json"

    checkpoint = ReplayCheckpoint(
        path,
        fingerprint="test",
    )

    checkpoint.update(
        [make_decision("job-1")],
        {"used_calls": 1},
    )

    restored = ReplayCheckpoint(
        path,
        fingerprint="test",
        resume=True,
    )

    assert "job-1" in restored.decisions
    assert restored.inference["used_calls"] == 1


def test_resume_excludes_unfinished(tmp_path):
    path = tmp_path / "checkpoint.json"

    checkpoint = ReplayCheckpoint(
        path,
        fingerprint="test",
    )

    checkpoint.update(
        [
            make_decision("job-1"),
            make_decision("job-2", "failed"),
            make_decision("job-3", "pending"),
        ],
        {"used_calls": 3},
    )

    restored = ReplayCheckpoint(
        path,
        fingerprint="test",
        resume=True,
    )

    assert set(restored.decisions) == {"job-1"}


def test_resume_rejects_changed_input(tmp_path):
    path = tmp_path / "checkpoint.json"

    ReplayCheckpoint(
        path,
        fingerprint="original",
    )

    with pytest.raises(ValueError):
        ReplayCheckpoint(
            path,
            fingerprint="changed",
            resume=True,
        )


def test_existing_checkpoint_not_overwritten(tmp_path):
    path = tmp_path / "checkpoint.json"

    ReplayCheckpoint(
        path,
        fingerprint="test",
    )

    with pytest.raises(FileExistsError):
        ReplayCheckpoint(
            path,
            fingerprint="test",
        )


def test_batch_updates_preserve_previous_results(tmp_path):
    checkpoint = ReplayCheckpoint(
        tmp_path / "checkpoint.json",
        fingerprint="test",
    )

    checkpoint.update(
        [make_decision("job-1")],
        {"used_calls": 1},
    )

    checkpoint.update(
        [make_decision("job-2")],
        {"used_calls": 2},
    )

    assert set(checkpoint.decisions) == {
        "job-1",
        "job-2",
    }
