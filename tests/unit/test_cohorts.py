from types import SimpleNamespace

import pytest

from talent_scout.processing.cohorts import (
    build_cohorts,
)
from talent_scout.schemas.retrieval import (
    RelevanceDecision,
)


def posting(posting_id):
    return SimpleNamespace(posting_id=posting_id)


def decision(
    posting_id,
    verdict,
    occupational_verdict,
):
    return RelevanceDecision(
        posting_id=posting_id,
        verdict=verdict,
        occupational_verdict=(occupational_verdict),
        reason="Test fixture",
        policy_version="2.1",
    )


def test_exact_match_in_both_cohorts():
    result = build_cohorts(
        [posting("1")],
        [
            decision(
                "1",
                "relevant",
                "relevant",
            )
        ],
    )

    assert len(result.exact) == 1
    assert len(result.occupational) == 1


def test_occupational_only_match():
    result = build_cohorts(
        [posting("1")],
        [
            decision(
                "1",
                "uncertain",
                "relevant",
            )
        ],
    )

    assert len(result.exact) == 0
    assert len(result.occupational) == 1
    assert len(result.uncertain) == 1


def test_explicit_exact_fit_mismatch():
    result = build_cohorts(
        [posting("1")],
        [
            decision(
                "1",
                "irrelevant",
                "relevant",
            )
        ],
    )

    assert len(result.exact) == 0
    assert len(result.occupational) == 1
    assert len(result.excluded) == 1


def test_unrelated_posting():
    result = build_cohorts(
        [posting("1")],
        [
            decision(
                "1",
                "irrelevant",
                "irrelevant",
            )
        ],
    )

    assert len(result.exact) == 0
    assert len(result.occupational) == 0


def test_missing_decision():
    result = build_cohorts(
        [posting("1")],
        [],
    )

    assert len(result.uncertain) == 1


def test_invalid_cohort_invariant():
    with pytest.raises(ValueError):
        build_cohorts(
            [posting("1")],
            [
                decision(
                    "1",
                    "relevant",
                    "uncertain",
                )
            ],
        )


def test_duplicate_posting_ids():
    with pytest.raises(ValueError):
        build_cohorts(
            [
                posting("1"),
                posting("1"),
            ],
            [],
        )


def test_cohort_statistics():
    result = build_cohorts(
        [
            posting("1"),
            posting("2"),
        ],
        [
            decision(
                "1",
                "relevant",
                "relevant",
            ),
            decision(
                "2",
                "uncertain",
                "relevant",
            ),
        ],
    )

    statistics = result.statistics()

    assert statistics["occupational_postings"] == 2

    assert statistics["exact_match_postings"] == 1

    assert statistics["occupational_only_postings"] == 1
