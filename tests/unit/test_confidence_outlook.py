from talent_scout.analytics.confidence import (
    assess_confidence,
)
from talent_scout.analytics.outlook import (
    classify_outlook,
)


def test_high_confidence():
    result = assess_confidence(
        supporting_postings=40,
        cohort_size=50,
        coverage="target_met",
        employer_concentration=20,
    )

    assert result.level == "High"


def test_medium_confidence():
    result = assess_confidence(
        supporting_postings=20,
        cohort_size=30,
        coverage="sufficient",
        employer_concentration=20,
    )

    assert result.level == "Medium"


def test_small_sample():
    result = assess_confidence(
        supporting_postings=2,
        cohort_size=2,
        coverage="limited",
        employer_concentration=50,
    )

    assert result.level == "Low"


def test_employer_concentration():
    result = assess_confidence(
        supporting_postings=100,
        cohort_size=100,
        coverage="target_met",
        employer_concentration=100,
    )

    assert result.level == "Low"


def test_incomplete_extraction():
    result = assess_confidence(
        supporting_postings=50,
        cohort_size=100,
        coverage="target_met",
        assessment_coverage=50,
        employer_concentration=20,
    )

    assert result.level == "Low"


def test_low_salary_coverage():
    result = assess_confidence(
        supporting_postings=20,
        cohort_size=100,
        coverage="target_met",
        employer_concentration=20,
        compensation=True,
    )

    assert result.level == "Low"


def test_limited_outlook():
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


def test_constraint_friction():
    result = classify_outlook(
        exact_count=10,
        occupational_count=100,
        unique_employers=5,
        recent_count=8,
        coverage="sufficient",
        minimum_postings=10,
        has_mandatory_constraints=True,
        confidence="Medium",
    )

    assert result.outlook == "Hard to fill"


def test_active_competition():
    result = classify_outlook(
        exact_count=60,
        occupational_count=80,
        unique_employers=12,
        recent_count=40,
        coverage="target_met",
        minimum_postings=10,
        has_mandatory_constraints=False,
        confidence="High",
    )

    assert result.outlook == "Competitive"
