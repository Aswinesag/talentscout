from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from talent_scout.analytics.skill_extraction import (
    build_skill_batches,
    extract_skill_batch,
    validate_extraction_batch,
)
from talent_scout.processing.inference_budget import (
    InferenceBudget,
)
from talent_scout.processing.rate_limiter import (
    InferenceWaitExceeded,
    TokenReservationExceeded,
)
from talent_scout.schemas.skills import (
    PostingSkillExtraction,
    SkillExtractionBatch,
    SkillMention,
)


def posting(posting_id: str):
    return SimpleNamespace(
        posting_id=posting_id,
        title="Data Analyst",
        description="Required experience with SQL and Python.",
    )


def response(*ids):
    return SkillExtractionBatch(
        extractions=[
            PostingSkillExtraction(
                posting_id=posting_id,
                skills=[
                    SkillMention(
                        name="SQL",
                        category="technical",
                        requirement_level="required",
                        evidence="Required experience with SQL",
                    )
                ],
            )
            for posting_id in ids
        ]
    )


def test_valid_batch():
    validate_extraction_batch(
        response("a", "b"),
        [posting("a"), posting("b")],
    )


def test_missing_posting():
    with pytest.raises(ValueError):
        validate_extraction_batch(
            response("a"),
            [posting("a"), posting("b")],
        )


def test_duplicate_posting():
    with pytest.raises(ValueError):
        validate_extraction_batch(
            response("a", "a"),
            [posting("a"), posting("b")],
        )


def test_unknown_posting():
    with pytest.raises(ValueError):
        validate_extraction_batch(
            response("b"),
            [posting("a")],
        )


def test_batch_size_limit():
    batches = build_skill_batches(
        [posting(str(i)) for i in range(250)],
        batch_size=3,
        max_characters=10000,
    )

    assert len(batches) == 84
    assert sum(map(len, batches)) == 250
    assert max(map(len, batches)) <= 3


def test_empty_batch():
    assert (
        build_skill_batches(
            [],
            batch_size=2,
            max_characters=1000,
        )
        == []
    )


def test_successful_extraction():
    model = Mock()
    model.invoke.return_value = response("a")

    controller = Mock()

    budget = InferenceBudget(max_calls=2)

    result = extract_skill_batch(
        [posting("a")],
        model,
        budget,
        controller,
    )

    assert result[0].execution_status == "completed"
    assert result[0].skills[0].canonical_name == "SQL"
    assert budget.used_calls == 1

    controller.register_success.assert_called_once()


def test_budget_exhausted():
    model = Mock()

    budget = InferenceBudget(
        max_calls=1,
        used_calls=1,
    )

    result = extract_skill_batch(
        [posting("a")],
        model,
        budget,
        Mock(),
    )

    assert result[0].execution_status == "pending"
    model.invoke.assert_not_called()


def test_wait_limit():
    model = Mock()
    controller = Mock()

    controller.acquire.side_effect = InferenceWaitExceeded("Waiting limit reached.")

    budget = InferenceBudget(max_calls=2)

    result = extract_skill_batch(
        [posting("a")],
        model,
        budget,
        controller,
    )

    assert result[0].execution_status == "pending"
    assert budget.halted_reason is not None
    assert budget.used_calls == 0

    model.invoke.assert_not_called()


def test_oversized_batch_splits():
    model = Mock()

    model.invoke.side_effect = [
        response("a"),
        response("b"),
    ]

    controller = Mock()

    controller.acquire.side_effect = [
        TokenReservationExceeded("Oversized batch"),
        None,
        None,
    ]

    budget = InferenceBudget(max_calls=3)

    result = extract_skill_batch(
        [posting("a"), posting("b")],
        model,
        budget,
        controller,
    )

    assert len(result) == 2

    assert all(item.execution_status == "completed" for item in result)

    assert budget.used_calls == 2


def test_single_oversized_posting():
    controller = Mock()

    controller.acquire.side_effect = TokenReservationExceeded("Oversized posting")

    budget = InferenceBudget(max_calls=2)

    result = extract_skill_batch(
        [posting("a")],
        Mock(),
        budget,
        controller,
    )

    assert result[0].execution_status == "pending"
    assert budget.used_calls == 0


def test_invalid_output_retry():
    model = Mock()

    model.invoke.side_effect = [
        response("wrong"),
        response("a"),
    ]

    budget = InferenceBudget(max_calls=3)

    result = extract_skill_batch(
        [posting("a")],
        model,
        budget,
        Mock(),
        max_attempts=2,
    )

    assert result[0].execution_status == "completed"
    assert budget.used_calls == 2


def test_failed_extraction_not_empty_success():
    model = Mock()

    model.invoke.side_effect = ValueError("Invalid structured output.")

    budget = InferenceBudget(max_calls=2)

    result = extract_skill_batch(
        [posting("a")],
        model,
        budget,
        Mock(),
        max_attempts=2,
    )

    assert result[0].execution_status == "failed"
    assert result[0].skills == []
    assert budget.used_calls == 2


def test_fabricated_evidence_rejected():
    model = Mock()

    model.invoke.return_value = SkillExtractionBatch(
        extractions=[
            PostingSkillExtraction(
                posting_id="a",
                skills=[
                    SkillMention(
                        name="TensorFlow",
                        category="tool",
                        requirement_level="required",
                        evidence="Required TensorFlow experience.",
                    )
                ],
            )
        ]
    )

    result = extract_skill_batch(
        [posting("a")],
        model,
        InferenceBudget(max_calls=2),
        Mock(),
    )

    assert result[0].skills == []
    assert result[0].rejected_mentions == 1


def test_empty_structured_response_fails_after_bounded_recovery():
    """Reproduce the Qwen Stage 2 skill-extraction failure offline.

    The candidate model returned schema-valid SkillExtractionBatch
    payloads with an empty extractions list (HTTP 200, no posting
    records at all). Production semantic validation must reject
    every attempt, retry within the bounded attempt loop, split a
    multi-posting batch, and finally record failed assessments --
    never invent extractions or accept the empty response.
    """

    model = Mock()
    model.invoke.return_value = SkillExtractionBatch(extractions=[])

    result = extract_skill_batch(
        [posting("a")],
        model,
        InferenceBudget(max_calls=4),
        Mock(),
    )

    assert result[0].execution_status == "failed"
    assert result[0].skills == []
    assert result[0].failure_reason == "Unexpected internal failure: ValueError."
    assert model.invoke.call_count == 2

    # A two-posting batch must additionally exercise the bounded
    # adaptive split before both postings are recorded as failed.
    model.reset_mock()

    pair_result = extract_skill_batch(
        [posting("a"), posting("b")],
        model,
        InferenceBudget(max_calls=12),
        Mock(),
    )

    assert [item.execution_status for item in pair_result] == ["failed", "failed"]

    assert all(
        item.failure_reason == "Unexpected internal failure: ValueError."
        for item in pair_result
    )

    # 2 pair attempts + 2 attempts per split half.
    assert model.invoke.call_count == 6


def test_validate_empty_extractions_rejected():
    with pytest.raises(ValueError, match="extraction count"):
        validate_extraction_batch(SkillExtractionBatch(extractions=[]), [posting("a")])
