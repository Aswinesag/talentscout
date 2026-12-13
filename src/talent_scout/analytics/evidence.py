from __future__ import annotations

from collections.abc import Iterable

from talent_scout.schemas.evidence import (
    CohortName,
    EvidenceReference,
)
from talent_scout.schemas.posting import JobPosting


def percentage(
    numerator: int,
    denominator: int,
) -> float:
    """Calculate a bounded sample percentage."""

    if numerator < 0 or denominator < 0:
        raise ValueError("Counts cannot be negative.")

    if numerator > denominator:
        raise ValueError("Numerator exceeds denominator.")

    if denominator == 0:
        return 0.0

    return round(
        numerator / denominator * 100,
        2,
    )


def validate_unique_postings(
    postings: Iterable[JobPosting],
) -> list[JobPosting]:
    """Reject duplicate IDs rather than inflate metrics."""

    result = list(postings)

    posting_ids = [posting.posting_id for posting in result]

    if len(set(posting_ids)) != len(posting_ids):
        raise ValueError("Duplicate posting IDs in analytical cohort.")

    return result


def build_evidence(
    metric_id: str,
    cohort: CohortName,
    supporting_ids: Iterable[str],
    denominator: int,
    methodology: str,
    limitations: Iterable[str] = (),
) -> EvidenceReference:
    """Build deterministic, traceable metric evidence."""

    posting_ids = sorted(set(supporting_ids))

    return EvidenceReference(
        metric_id=metric_id,
        cohort=cohort,
        posting_ids=posting_ids,
        supporting_posting_count=len(posting_ids),
        denominator=denominator,
        methodology=methodology,
        limitations=list(dict.fromkeys(limitations)),
    )
