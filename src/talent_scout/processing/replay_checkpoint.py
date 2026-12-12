from __future__ import annotations

import hashlib
import json
from pathlib import Path

from talent_scout.processing.assessment_cache import (
    load_completed_assessments,
)
from talent_scout.processing.persistence import (
    atomic_write_json,
)
from talent_scout.schemas.retrieval import (
    RelevanceDecision,
)


def fingerprint_payload(
    payload: dict,
) -> str:

    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class ReplayCheckpoint:
    """Persistent single-writer replay checkpoint."""

    VERSION = 1

    def __init__(
        self,
        path: Path,
        fingerprint: str,
        resume: bool = False,
    ) -> None:

        self.path = Path(path)
        self.fingerprint = fingerprint

        self.decisions: dict[str, RelevanceDecision] = {}

        self.inference: dict = {}

        if resume:
            self._restore()

        elif self.path.exists():
            raise FileExistsError("Replay checkpoint already exists.")

        else:
            self.save()

    def _restore(self) -> None:

        data = json.loads(self.path.read_text(encoding="utf-8"))

        if data.get("version") != self.VERSION:
            raise ValueError("Unsupported checkpoint version.")

        if data.get("fingerprint") != self.fingerprint:
            raise ValueError("Replay input or configuration changed.")

        self.decisions = load_completed_assessments(
            data.get("decisions", []),
            policy_version="2.1",
        )

        self.inference = data.get("inference", {})

    def update(
        self,
        decisions: list[RelevanceDecision],
        inference: dict,
    ) -> None:

        self.decisions.update({decision.posting_id: decision for decision in decisions})

        self.inference = dict(inference)

        self.save()

    def save(self) -> None:

        atomic_write_json(
            self.path,
            {
                "version": self.VERSION,
                "fingerprint": self.fingerprint,
                "decisions": [
                    decision.model_dump(mode="json")
                    for decision in self.decisions.values()
                ],
                "inference": self.inference,
            },
        )
