import pytest

from talent_scout.graph.nodes.planning import (
    is_acceptable_variant,
    normalize_titles,
)


@pytest.mark.parametrize(
    "variant",
    [
        "Systems Engineer",
        "Application Engineer",
        "AI Trainer",
        "Data Annotator",
        "Model Evaluator",
        "Software Engineer I",
        "Software Engineer II",
        "Senior Software Engineer",
        "Software Engineer (General)",
        "Software Engineer (All Levels)",
    ],
)
def test_reject_inappropriate_variants(
    variant,
):
    assert not is_acceptable_variant(
        "Software Engineer",
        variant,
    )


@pytest.mark.parametrize(
    "variant",
    [
        "Software Developer",
        "Software Development Engineer",
        "Software Engineer",
    ],
)
def test_accept_equivalent_variants(
    variant,
):
    assert is_acceptable_variant(
        "Software Engineer",
        variant,
    )


def test_preserve_requested_seniority():
    assert is_acceptable_variant(
        "Senior Backend Engineer",
        "Senior Backend Developer",
    )


def test_reject_different_seniority():
    assert not is_acceptable_variant(
        "Senior Backend Engineer",
        "Junior Backend Engineer",
    )


def test_separately_specified_seniority():
    assert is_acceptable_variant(
        "Backend Engineer",
        "Senior Backend Developer",
        seniority="Senior",
    )


def test_reject_narrow_api_variant():
    assert not is_acceptable_variant(
        "Senior Backend Engineer",
        "Senior API Engineer",
    )


def test_reject_different_numeric_level():
    assert not is_acceptable_variant(
        "Software Engineer II",
        "Software Engineer III",
    )


def test_preserve_numeric_level():
    assert is_acceptable_variant(
        "Software Engineer II",
        "Software Developer II",
    )


def test_normalize_titles():
    result = normalize_titles(
        primary_title="Software Engineer",
        variants=[
            "software engineer",
            "Software Developer",
            "Systems Engineer",
            "Software Engineer I",
            "Software Development Engineer",
        ],
    )

    assert result == [
        "Software Engineer",
        "Software Developer",
        "Software Development Engineer",
    ]


def test_primary_title_always_preserved():
    result = normalize_titles(
        primary_title="AI Trainer",
        variants=[],
    )

    assert result == ["AI Trainer"]


def test_maximum_title_count():
    result = normalize_titles(
        primary_title="Data Analyst",
        variants=[f"Data Analyst Variant {index}" for index in range(20)],
    )

    assert len(result) == 6
