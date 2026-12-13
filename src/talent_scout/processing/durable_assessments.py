from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel

from talent_scout.processing.persistence import atomic_write_json


def fingerprint(value: object) -> str:
    serialized = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class CheckpointMismatchError(ValueError):
    """Checkpoint inputs or policy do not match."""


class DurableAssessmentStore[T: BaseModel]:
    VERSION = 1

    def __init__(
        self,
        path: Path,
        schema: type[T],
        *,
        task: str,
        policy_version: str,
        model_name: str,
        prompt: str,
        request_context: dict,
        posting_payloads: dict[str, dict],
    ) -> None:
        self.path = path
        self.schema = schema
        self.task = task

        self.expected_ids = set(posting_payloads)

        self.input_fingerprint = fingerprint(
            {
                "task": task,
                "policy_version": policy_version,
                "model_name": model_name,
                "prompt": prompt,
                "schema": schema.model_json_schema(),
                "request_context": request_context,
                "postings": posting_payloads,
            }
        )

        self.completed: dict[str, T] = {}
        self.calls_reserved = 0

    def restore(self) -> int:
        if not self.path.exists():
            return 0

        data = json.loads(self.path.read_text(encoding="utf-8"))

        if (
            data.get("version") != self.VERSION
            or data.get("task") != self.task
            or data.get("fingerprint") != self.input_fingerprint
        ):
            raise CheckpointMismatchError(
                "Checkpoint inputs or assessment policy changed."
            )

        restored: dict[str, T] = {}

        for posting_id, record in data["completed"].items():
            if posting_id not in self.expected_ids:
                raise CheckpointMismatchError(
                    "Checkpoint contains an unexpected posting."
                )

            assessment = self.schema.model_validate(record)

            if assessment.posting_id != posting_id:
                raise CheckpointMismatchError("Checkpoint posting identifier mismatch.")

            if assessment.execution_status != "completed":
                raise CheckpointMismatchError(
                    "Checkpoint contains an incomplete assessment."
                )

            restored[posting_id] = assessment

        calls = data.get("calls_reserved", 0)

        if not isinstance(calls, int) or isinstance(calls, bool) or calls < 0:
            raise CheckpointMismatchError("Invalid checkpoint call accounting.")

        self.completed = restored
        self.calls_reserved = calls

        return len(restored)

    def persist(self) -> None:
        atomic_write_json(
            self.path,
            {
                "version": self.VERSION,
                "task": self.task,
                "fingerprint": self.input_fingerprint,
                "calls_reserved": self.calls_reserved,
                "completed": {
                    posting_id: assessment.model_dump(mode="json")
                    for posting_id, assessment in sorted(self.completed.items())
                },
            },
        )

    def reserve_call(
        self,
        *,
        max_calls: int,
    ) -> None:
        if max_calls < 1:
            raise ValueError("Maximum calls must be positive.")

        if self.calls_reserved >= max_calls:
            raise RuntimeError("Persistent inference call budget exhausted.")

        self.calls_reserved += 1

        try:
            self.persist()
        except Exception:
            self.calls_reserved -= 1
            raise

    def update(
        self,
        assessments: list[T],
    ) -> None:
        updated = dict(self.completed)
        seen: set[str] = set()

        for item in assessments:
            assessment = self.schema.model_validate(item)

            posting_id = assessment.posting_id

            if posting_id not in self.expected_ids:
                raise ValueError("Unexpected assessment posting identifier.")

            if posting_id in seen:
                raise ValueError("Duplicate assessment in checkpoint update.")

            seen.add(posting_id)

            if assessment.execution_status == "completed":
                updated[posting_id] = assessment

        previous = self.completed
        self.completed = updated

        try:
            self.persist()
        except Exception:
            self.completed = previous
            raise

    def pending_ids(self) -> set[str]:
        return self.expected_ids - set(self.completed)
