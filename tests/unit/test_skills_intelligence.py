import pytest

from talent_scout.analytics.skill_aggregation import (
    aggregate_skills,
)
from talent_scout.analytics.skill_evidence import (
    contains_skill,
)
from talent_scout.analytics.skill_registry import (
    resolve_skill,
)
from talent_scout.schemas.skills import (
    PostingSkillAssessment,
    VerifiedSkill,
)


def make_assessment(
    posting_id: str,
    skill: str = "SQL",
) -> PostingSkillAssessment:
    return PostingSkillAssessment(
        posting_id=posting_id,
        execution_status="completed",
        skills=[
            VerifiedSkill(
                canonical_name=skill,
                original_name=skill,
                category="technical",
                requirement_level="required",
                evidence=f"Experience with {skill}",
            )
        ],
    )


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("postgres", "PostgreSQL"),
        ("K8s", "Kubernetes"),
        ("ReactJS", "React"),
        ("POWERBI", "Power BI"),
        ("amazon web services", "AWS"),
        ("python3", "Python"),
        ("cpp", "C++"),
        ("csharp", "C#"),
    ],
)
def test_canonical_aliases(alias, expected):
    assert (
        resolve_skill(
            alias,
            "technical",
        ).name
        == expected
    )


def test_unknown_skill_preserved():
    assert (
        resolve_skill(
            "Clinical Documentation",
            "domain",
        ).name
        == "Clinical Documentation"
    )


def test_skill_boundary():
    assert not contains_skill("JavaScript", "Java")


def test_symbol_skill_boundary():
    assert not contains_skill("C++", "C")
    assert contains_skill("Experience with C++", "C++")


def test_skill_alias_evidence():
    assert contains_skill(
        "Experience with Postgres",
        "PostgreSQL",
    )


def test_empty_aggregation():
    result = aggregate_skills(
        [],
        [],
        "exact_match",
    )

    assert result.unique_skills == 0
    assert result.total_postings == 0


def test_frequency():
    result = aggregate_skills(
        ["a", "b", "c"],
        [
            make_assessment("a"),
            make_assessment("b"),
            PostingSkillAssessment(
                posting_id="c",
                execution_status="completed",
            ),
        ],
        "exact_match",
    )

    assert result.frequencies[0].posting_count == 2
    assert result.frequencies[0].frequency_percentage == 66.67


def test_incomplete_extraction():
    result = aggregate_skills(
        ["a", "b", "c"],
        [
            make_assessment("a"),
            PostingSkillAssessment(
                posting_id="b",
                execution_status="failed",
                failure_reason="Rate limit",
            ),
        ],
        "exact_match",
    )

    assert result.completed_assessments == 1
    assert result.failed_assessments == 1
    assert result.pending_assessments == 1
    assert result.extraction_coverage_percentage == 33.33
    assert result.frequencies[0].frequency_percentage == 100


def test_cohort_isolation():
    result = aggregate_skills(
        ["a"],
        [
            make_assessment("a", "SQL"),
            make_assessment("b", "Python"),
        ],
        "exact_match",
    )

    assert result.unique_skills == 1
    assert result.frequencies[0].canonical_name == "SQL"


def test_duplicate_posting_ids():
    with pytest.raises(ValueError):
        aggregate_skills(
            ["a", "a"],
            [],
            "exact_match",
        )


def test_duplicate_assessments():
    with pytest.raises(ValueError):
        aggregate_skills(
            ["a"],
            [
                make_assessment("a"),
                make_assessment("a"),
            ],
            "exact_match",
        )


def test_large_dataset():
    ids = [str(index) for index in range(250)]

    assessments = [make_assessment(posting_id) for posting_id in ids[:160]]

    assessments.extend(
        PostingSkillAssessment(
            posting_id=posting_id,
            execution_status="completed",
        )
        for posting_id in ids[160:]
    )

    result = aggregate_skills(
        ids,
        assessments,
        "occupational",
    )

    assert result.completed_assessments == 250
    assert result.frequencies[0].posting_count == 160
    assert result.frequencies[0].frequency_percentage == 64
