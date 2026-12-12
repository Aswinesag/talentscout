from talent_scout.graph.nodes.intake import (
    merge_questions,
    question_topic,
)


def test_role_question_classification():
    assert question_topic("Which engineering discipline?") == "role"


def test_location_question_classification():
    assert question_topic("Which city should the search cover?") == "location"


def test_semantic_question_deduplication():
    result = merge_questions(
        required=["What specific job title are you hiring for?"],
        generated=[
            "Which engineering discipline?",
            "Which city should the search cover?",
        ],
    )

    assert result == [
        "Which engineering discipline?",
        "Which city should the search cover?",
    ]


def test_mandatory_question_preserved():
    result = merge_questions(
        required=["Which country is the requested location in?"],
        generated=[],
    )

    assert result == ["Which country is the requested location in?"]


def test_question_limit():
    result = merge_questions(
        required=[
            "What specific job title?",
            "Which city?",
        ],
        generated=[
            "Which currency?",
            "What seniority?",
            "Remote or hybrid?",
        ],
    )

    assert len(result) == 3


def test_empty_questions():
    assert merge_questions([], []) == []
