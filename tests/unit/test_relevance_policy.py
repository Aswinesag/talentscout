import pytest

from talent_scout.processing.posting_signals import (
    detect_ai_training_role,
    detect_non_vacancy,
    infer_work_mode,
)
from talent_scout.processing.relevance_policy import (
    resolve_assessment,
    resolve_statuses,
)
from talent_scout.schemas.relevance import (
    ConstraintAssessment,
    PostingAssessment,
    RequirementAssessment,
)
from talent_scout.schemas.search import SearchPlan


def constraint(status="match"):
    return ConstraintAssessment(
        status=status,
        evidence="Test fixture evidence",
        reason="Test fixture assessment",
    )


def make_plan(**overrides):
    data = {
        "primary_title": "Senior Backend Engineer",
        "title_variants": [
            "Senior Backend Engineer",
            "Senior Backend Developer",
        ],
        "location": "London",
        "country_code": "gb",
        "lookback_days": 30,
        "target_postings": 250,
        "minimum_postings": 50,
        "seniority": "Senior",
        "work_mode": "hybrid",
        "currency": "GBP",
        "details": ["Python and PostgreSQL experience"],
    }

    data.update(overrides)

    return SearchPlan(**data)


def make_assessment(**overrides):
    data = {
        "posting_id": "test:001",
        "occupation": constraint(),
        "geography": constraint(),
        "seniority": constraint(),
        "work_mode": constraint(),
        "active_vacancy": constraint(),
        "requirements": [
            RequirementAssessment(
                requirement=("Python and PostgreSQL experience"),
                assessment=constraint(),
            )
        ],
    }

    data.update(overrides)

    return PostingAssessment(**data)


@pytest.mark.parametrize(
    ("statuses", "expected"),
    [
        (["match", "match"], "relevant"),
        (["match", "unknown"], "uncertain"),
        (["match", "mismatch"], "irrelevant"),
        (["unknown", "mismatch"], "irrelevant"),
        (["not_applicable"], "uncertain"),
        ([], "uncertain"),
    ],
)
def test_status_resolution(statuses, expected):
    assert resolve_statuses(statuses) == expected


def test_exact_match():
    result = resolve_assessment(
        make_assessment(),
        make_plan(),
    )

    assert result.verdict == "relevant"
    assert result.occupational_verdict == "relevant"


def test_unknown_work_mode():
    result = resolve_assessment(
        make_assessment(
            work_mode=constraint("unknown"),
        ),
        make_plan(),
    )

    assert result.verdict == "uncertain"
    assert result.occupational_verdict == "relevant"


def test_work_mode_mismatch():
    result = resolve_assessment(
        make_assessment(
            work_mode=constraint("mismatch"),
        ),
        make_plan(),
    )

    assert result.verdict == "irrelevant"
    assert result.occupational_verdict == "relevant"


def test_occupation_mismatch():
    result = resolve_assessment(
        make_assessment(
            occupation=constraint("mismatch"),
        ),
        make_plan(),
    )

    assert result.verdict == "irrelevant"
    assert result.occupational_verdict == "irrelevant"


def test_non_active_vacancy():
    result = resolve_assessment(
        make_assessment(
            active_vacancy=constraint("mismatch"),
        ),
        make_plan(),
    )

    assert result.verdict == "irrelevant"
    assert result.occupational_verdict == "irrelevant"


def test_missing_requirement():
    result = resolve_assessment(
        make_assessment(requirements=[]),
        make_plan(),
    )

    assert result.verdict == "uncertain"


def test_optional_requirement():
    plan = make_plan(
        details=["Python preferred"],
    )

    result = resolve_assessment(
        make_assessment(requirements=[]),
        plan,
    )

    assert result.verdict == "relevant"


def test_unspecified_work_mode():
    result = resolve_assessment(
        make_assessment(
            work_mode=constraint("unknown"),
        ),
        make_plan(work_mode=None),
    )

    assert result.verdict == "relevant"


def test_hybrid_description():
    assert (
        infer_work_mode(
            "Senior Backend Engineer",
            "London (Flexible Hybrid)",
        )
        == "hybrid"
    )


def test_hybrid_role_description():
    assert (
        infer_work_mode(
            "Backend Engineer",
            "This will be a hybrid role based in London.",
        )
        == "hybrid"
    )


def test_unknown_work_mode_signal():
    assert (
        infer_work_mode(
            "Backend Engineer",
            "Build distributed software systems.",
        )
        == "unknown"
    )


def test_conflicting_work_modes():
    assert (
        infer_work_mode(
            "Backend Engineer",
            "Hybrid working or fully remote.",
        )
        == "unknown"
    )


def test_negated_remote():
    assert (
        infer_work_mode(
            "Backend Engineer",
            "This is not a remote role.",
        )
        == "unknown"
    )


def test_ai_trainer_detection():
    assert detect_ai_training_role("Software Developer - AI Trainer") is not None


def test_genuine_ai_engineer():
    assert detect_ai_training_role("Senior AI Software Engineer") is None


def test_uncommissioned_vacancy():
    assert (
        detect_non_vacancy(
            "These are not roles we have been formally instructed on today."
        )
        is not None
    )


def test_active_job_advertisement():
    assert detect_non_vacancy("We are hiring a Senior Backend Engineer.") is None
