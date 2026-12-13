"""Three-class hiring outlook policy tests (Phase 5D/D4).

All three classifications must be reachable through defensible
posting-based scenarios; insufficient evidence always yields
Competitive with Low confidence and an explicit inconclusive
reason. Zero retrieved postings is never Hard to fill.
"""

from talent_scout.analytics.outlook import (
    OUTLOOK_LIMITATIONS,
    OUTLOOK_METHODOLOGY,
    classify_outlook,
)


def test_favourable_is_reachable():
    result = classify_outlook(
        exact_count=40,
        occupational_count=40,
        unique_employers=8,
        recent_count=14,
        coverage="target_met",
        minimum_postings=10,
        has_mandatory_constraints=False,
        confidence="High",
        employer_concentration=12.5,
        assessment_completeness=100.0,
    )

    assert result.outlook == "Favourable"
    assert result.confidence == "High"
    assert result.supporting_postings == 40


def test_competitive_is_reachable_through_active_activity():
    result = classify_outlook(
        exact_count=60,
        occupational_count=80,
        unique_employers=12,
        recent_count=40,
        coverage="target_met",
        minimum_postings=10,
        has_mandatory_constraints=False,
        confidence="High",
        employer_concentration=20.0,
    )

    assert result.outlook == "Competitive"


def test_hard_to_fill_is_reachable():
    result = classify_outlook(
        exact_count=8,
        occupational_count=60,
        unique_employers=4,
        recent_count=2,
        coverage="sufficient",
        minimum_postings=10,
        has_mandatory_constraints=True,
        confidence="Medium",
        employer_concentration=20.0,
        assessment_completeness=100.0,
    )

    assert result.outlook == "Hard to fill"


def test_insufficient_evidence_is_inconclusive():
    result = classify_outlook(
        exact_count=4,
        occupational_count=4,
        unique_employers=1,
        recent_count=4,
        coverage="limited",
        minimum_postings=10,
        has_mandatory_constraints=False,
        confidence="Low",
    )

    assert result.outlook == "Competitive"
    assert result.confidence == "Low"
    assert "inconclusive" in result.reason


def test_low_confidence_blocks_favourable_classification():
    result = classify_outlook(
        exact_count=40,
        occupational_count=40,
        unique_employers=8,
        recent_count=14,
        coverage="target_met",
        minimum_postings=10,
        has_mandatory_constraints=False,
        confidence="Low",
        employer_concentration=12.5,
    )

    assert result.outlook == "Competitive"
    assert result.confidence == "Low"


def test_zero_postings_is_never_hard_to_fill_or_favourable():
    for coverage in {"empty", "incomplete"}:
        result = classify_outlook(
            exact_count=0,
            occupational_count=0,
            unique_employers=0,
            recent_count=0,
            coverage=coverage,
            minimum_postings=10,
            has_mandatory_constraints=True,
            confidence="Low",
        )

        assert result.outlook == "Competitive"


def test_zero_postings_with_favourable_parameters_stays_conservative():
    result = classify_outlook(
        exact_count=0,
        occupational_count=0,
        unique_employers=0,
        recent_count=0,
        coverage="sufficient",
        minimum_postings=1,
        has_mandatory_constraints=False,
        confidence="Medium",
    )

    assert result.outlook == "Competitive"
    assert result.confidence == "Low"


def test_incomplete_assessments_block_directional_classification():
    result = classify_outlook(
        exact_count=40,
        occupational_count=40,
        unique_employers=8,
        recent_count=14,
        coverage="target_met",
        minimum_postings=10,
        has_mandatory_constraints=False,
        confidence="High",
        employer_concentration=12.5,
        assessment_completeness=80.0,
    )

    assert result.outlook == "Competitive"
    assert result.confidence == "Low"
    assert "inconclusive" in result.reason


def test_dominant_employer_blocks_favourable_classification():
    result = classify_outlook(
        exact_count=40,
        occupational_count=40,
        unique_employers=8,
        recent_count=14,
        coverage="target_met",
        minimum_postings=10,
        has_mandatory_constraints=False,
        confidence="High",
        employer_concentration=60.0,
    )

    assert result.outlook == "Competitive"


def test_outlook_carries_methodology_and_limitations():
    result = classify_outlook(
        exact_count=40,
        occupational_count=40,
        unique_employers=8,
        recent_count=14,
        coverage="target_met",
        minimum_postings=10,
        has_mandatory_constraints=False,
        confidence="High",
        employer_concentration=12.5,
    )

    assert result.methodology == OUTLOOK_METHODOLOGY
    assert list(result.limitations) == list(OUTLOOK_LIMITATIONS)
    assert "not candidate" in " ".join(result.limitations).casefold() or (
        "candidate availability" in " ".join(result.limitations)
    )


def test_outlook_reports_single_classification():
    result = classify_outlook(
        exact_count=40,
        occupational_count=40,
        unique_employers=8,
        recent_count=14,
        coverage="target_met",
        minimum_postings=10,
        has_mandatory_constraints=False,
        confidence="High",
        employer_concentration=12.5,
    )

    assert result.outlook in {"Favourable", "Competitive", "Hard to fill"}
    assert result.reason
    assert result.supporting_postings >= 0


def test_invalid_counts_rejected():
    import pytest

    with pytest.raises(ValueError):
        classify_outlook(
            exact_count=50,
            occupational_count=40,
            unique_employers=5,
            recent_count=10,
            coverage="target_met",
            minimum_postings=10,
            has_mandatory_constraints=False,
            confidence="High",
        )
