from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

VALID_STATUSES = {
    "completed",
    "failed",
    "pending",
}


@dataclass(frozen=True, slots=True)
class AssessmentCoverage:
    expected: int
    completed: int
    failed: int
    pending: int
    missing_ids: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return (
            self.completed == self.expected
            and self.failed == 0
            and self.pending == 0
            and not self.missing_ids
        )


def verify_assessment_coverage(
    expected_ids: Iterable[str],
    assessments: Iterable,
    *,
    require_all_records: bool = True,
) -> AssessmentCoverage:
    identifiers = list(expected_ids)

    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate identifiers in expected posting cohort.")

    expected = set(identifiers)
    seen: set[str] = set()
    counts: Counter[str] = Counter()

    for assessment in assessments:
        posting_id = assessment.posting_id
        status = assessment.execution_status

        if posting_id not in expected:
            raise ValueError("Assessment references an unexpected posting.")

        if posting_id in seen:
            raise ValueError("Duplicate posting assessment.")

        if status not in VALID_STATUSES:
            raise ValueError("Invalid assessment execution status.")

        seen.add(posting_id)
        counts[status] += 1

    missing = tuple(sorted(expected - seen))

    if missing and require_all_records:
        raise ValueError(f"{len(missing)} posting assessments are missing.")

    return AssessmentCoverage(
        expected=len(expected),
        completed=counts["completed"],
        failed=counts["failed"],
        pending=counts["pending"],
        missing_ids=missing,
    )
