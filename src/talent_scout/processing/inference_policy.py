from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from talent_scout.processing.rate_limiter import estimate_tokens


class InferenceTask(StrEnum):
    RELEVANCE = "relevance"
    SKILLS = "skills"
    SYNTHESIS = "synthesis"


@dataclass(frozen=True, slots=True)
class InferencePolicy:
    task: InferenceTask
    schema_tokens: int
    base_output_tokens: int
    output_tokens_per_posting: int
    max_output_tokens: int
    max_batch_items: int

    def output_budget(self, posting_count: int) -> int:
        if posting_count < 0:
            raise ValueError("Posting count cannot be negative.")

        required = (
            self.base_output_tokens + posting_count * self.output_tokens_per_posting
        )

        if required > self.max_output_tokens:
            raise ValueError("Batch exceeds the task output allowance.")

        return required

    def estimate(
        self,
        messages: list,
        posting_count: int,
    ) -> int:
        serialized = json.dumps(
            [
                {
                    "type": message.type,
                    "content": message.content,
                }
                for message in messages
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )

        return (
            estimate_tokens(serialized)
            + self.schema_tokens
            + self.output_budget(posting_count)
        )


POLICIES = {
    InferenceTask.RELEVANCE: InferencePolicy(
        task=InferenceTask.RELEVANCE,
        schema_tokens=1200,
        base_output_tokens=256,
        output_tokens_per_posting=650,
        max_output_tokens=4800,
        max_batch_items=6,
    ),
    InferenceTask.SKILLS: InferencePolicy(
        task=InferenceTask.SKILLS,
        schema_tokens=1000,
        base_output_tokens=256,
        output_tokens_per_posting=600,
        max_output_tokens=4200,
        max_batch_items=6,
    ),
    InferenceTask.SYNTHESIS: InferencePolicy(
        task=InferenceTask.SYNTHESIS,
        schema_tokens=400,
        base_output_tokens=768,
        output_tokens_per_posting=0,
        max_output_tokens=768,
        max_batch_items=1,
    ),
}

# Fixed per-task output budgets and batch-size ceilings.
# Calibrated schema/output reserves must never exceed these.
OUTPUT_BUDGETS = {
    InferenceTask.RELEVANCE: 4800,
    InferenceTask.SKILLS: 4200,
    InferenceTask.SYNTHESIS: 768,
}


def get_policy(
    task: InferenceTask | str,
    settings: Any = None,
) -> InferencePolicy:
    """Return the task policy, optionally calibrated from settings.

    ``settings`` reserves replace the conservative defaults
    when provided. Fixed output budgets and batch-size limits
    are preserved regardless of calibration; a configuration
    whose output reserve would exceed the fixed budget is
    rejected at admission time by ``output_budget``.
    """

    resolved = POLICIES[InferenceTask(task)]

    if settings is None:
        return resolved

    prefix = {
        InferenceTask.RELEVANCE: "relevance",
        InferenceTask.SKILLS: "skills",
        InferenceTask.SYNTHESIS: "synthesis",
    }[InferenceTask(task)]

    return InferencePolicy(
        task=resolved.task,
        schema_tokens=getattr(
            settings,
            f"{prefix}_schema_reserve",
            resolved.schema_tokens,
        ),
        base_output_tokens=getattr(
            settings,
            f"{prefix}_base_output_reserve",
            resolved.base_output_tokens,
        ),
        output_tokens_per_posting=getattr(
            settings,
            f"{prefix}_output_reserve_per_posting",
            resolved.output_tokens_per_posting,
        ),
        max_output_tokens=resolved.max_output_tokens,
        max_batch_items=resolved.max_batch_items,
    )
