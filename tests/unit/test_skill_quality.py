import pytest

from talent_scout.analytics.skill_evidence import (
    contains_explicit_exclusion,
    validate_requirement_level,
)
from talent_scout.analytics.skill_quality import (
    is_meaningful_skill,
    skill_rejection_reason,
)


@pytest.mark.parametrize(
    ("name", "evidence"),
    [
        ("performance", "analyzes performance"),
        ("compatibility", "enforces compatibility"),
        ("cross-service issues", "resolves cross-service issues"),
        ("adoption playbooks", "produces adoption playbooks"),
        ("migration guides", "produces migration guides"),
        ("capacity optimizations", "capacity optimizations"),
    ],
)
def test_vague_skill_fragments_are_rejected(
    name,
    evidence,
):
    assert not is_meaningful_skill(name, evidence)


@pytest.mark.parametrize(
    ("name", "evidence"),
    [
        ("Python", "Python experience is required"),
        ("SQL", "Strong SQL knowledge"),
        ("Distributed systems", "design distributed systems"),
        ("Capacity planning", "drives capacity planning"),
        ("Application development", "application development"),
        ("Patient assessment", "experience in patient assessment"),
        ("Contract negotiation", "contract negotiation skills"),
        ("Financial modelling", "financial modelling expertise"),
    ],
)
def test_transferable_competencies_are_retained(
    name,
    evidence,
):
    assert is_meaningful_skill(name, evidence)


def test_team_name_is_not_platform_proficiency():
    reason = skill_rejection_reason(
        "Oracle Cloud Infrastructure",
        "Oracle Cloud Infrastructure's Cross Domain Solutions team",
    )

    assert reason == ("team_context_without_competency_evidence")


def test_explicit_platform_experience_is_retained():
    assert is_meaningful_skill(
        "Oracle Cloud Infrastructure",
        "Experience using Oracle Cloud Infrastructure",
    )


def test_empty_evidence_is_rejected():
    assert not is_meaningful_skill(
        "Python",
        "",
    )


def test_unknown_competency_is_not_automatically_rejected():
    assert is_meaningful_skill(
        "Quantum error correction",
        "Research experience in quantum error correction",
    )


def test_required_level_with_explicit_evidence():
    assert (
        validate_requirement_level(
            "required",
            "Python experience is required",
        )
        == "required"
    )


def test_unsupported_required_level_is_downgraded():
    assert (
        validate_requirement_level(
            "required",
            "Python",
        )
        == "mentioned"
    )


def test_preferred_level_with_explicit_evidence():
    assert (
        validate_requirement_level(
            "preferred",
            "SQL experience is preferred",
        )
        == "preferred"
    )


def test_unsupported_preferred_level_is_downgraded():
    assert (
        validate_requirement_level(
            "preferred",
            "SQL",
        )
        == "mentioned"
    )


def test_mentioned_level_is_preserved():
    assert (
        validate_requirement_level(
            "mentioned",
            "Python is used for data processing",
        )
        == "mentioned"
    )


@pytest.mark.parametrize(
    "evidence",
    [
        "Python is not required",
        "Python experience is not necessary",
        "No Python experience required",
    ],
)
def test_explicit_skill_exclusion(evidence):
    assert contains_explicit_exclusion(
        evidence,
        "Python",
    )


def test_positive_requirement_is_not_exclusion():
    assert not contains_explicit_exclusion(
        "Python experience is required",
        "Python",
    )


def test_unrelated_exclusion_does_not_remove_skill():
    assert not contains_explicit_exclusion(
        "Java is not required. Python is required.",
        "Python",
    )
