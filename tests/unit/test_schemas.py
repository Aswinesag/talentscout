import pytest
from pydantic import ValidationError

from talent_scout.schemas.clarification import (
    ClarificationRound,
)
from talent_scout.schemas.request import HiringRequest
from talent_scout.schemas.search import SearchPlan


def valid_plan_data() -> dict:
    return {
        "primary_title": "Data Analyst",
        "title_variants": [
            "Data Analyst",
            "Data Analytics Analyst",
        ],
        "location": "Bangalore",
        "country_code": "in",
        "lookback_days": 30,
        "target_postings": 250,
        "minimum_postings": 50,
    }


def test_valid_search_plan():
    plan = SearchPlan(**valid_plan_data())

    assert plan.primary_title == "Data Analyst"
    assert plan.country_code == "in"
    assert plan.target_postings == 250


def test_invalid_country():
    data = valid_plan_data()
    data["country_code"] = "IND"

    with pytest.raises(ValidationError):
        SearchPlan(**data)


def test_invalid_search_limits():
    data = valid_plan_data()
    data["minimum_postings"] = 300

    with pytest.raises(ValidationError):
        SearchPlan(**data)


def test_invalid_lookback():
    data = valid_plan_data()
    data["lookback_days"] = 120

    with pytest.raises(ValidationError):
        SearchPlan(**data)


def test_duplicate_titles():
    data = valid_plan_data()

    data["title_variants"] = [
        "Data Analyst",
        "data analyst",
    ]

    with pytest.raises(ValidationError):
        SearchPlan(**data)


def test_missing_primary_title():
    data = valid_plan_data()

    data["title_variants"] = ["Analytics Specialist"]

    with pytest.raises(ValidationError):
        SearchPlan(**data)


def test_invalid_currency():
    data = valid_plan_data()
    data["currency"] = "dollars"

    with pytest.raises(ValidationError):
        SearchPlan(**data)


def test_clarification_answer_mismatch():
    with pytest.raises(ValidationError):
        ClarificationRound(
            questions=[
                "Which role?",
                "Which location?",
            ],
            answers=[
                "Software Engineer",
            ],
        )


def test_valid_clarification_round():
    result = ClarificationRound(
        questions=["Which engineering discipline?"],
        answers=["Software engineering"],
    )

    assert len(result.questions) == 1
    assert len(result.answers) == 1


def test_optional_hiring_information():
    request = HiringRequest(
        role="Data Analyst",
        location="Bangalore",
        country_code="in",
        seniority=None,
        work_mode=None,
        currency=None,
        details=[],
    )

    assert request.seniority is None
    assert request.work_mode is None
    assert request.currency is None
