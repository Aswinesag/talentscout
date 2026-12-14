"""Evaluation-utility telemetry accounting tests (hybrid benchmark audit).

Covers the confirmed accounting defects found while reconciling the
live hybrid benchmark log against persisted inference statistics:

- usage reported by a failed structured parse must count toward
  total actual tokens (production ``parse_structured_response``
  already records it; the evaluator previously dropped it);
- a schema-valid HTTP response that fails structured parsing is a
  failed provider request, not a successful response;
- benchmark synthesis usage must be recorded and included in the
  combined metrics (previously the synthesis model was not
  recorded at all).

All tests are offline provider-boundary doubles; no live inference.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from talent_scout.processing.inference_controller import InferenceController
from talent_scout.processing.rate_limiter import RateLimiter
from talent_scout.reporting.selection import DiscretionarySelection
from talent_scout.schemas.relevance import (
    ConstraintAssessment,
    PostingAssessment,
    PostingAssessmentBatch,
)
from talent_scout.schemas.skills import (
    PostingSkillExtraction,
    SkillExtractionBatch,
    SkillMention,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)

    module = importlib.util.module_from_spec(spec)

    sys.modules.setdefault(name, module)

    spec.loader.exec_module(module)

    return module


@pytest.fixture(scope="module")
def evaluation():
    return _load(
        "evaluate_candidate_model",
        REPO_ROOT / "scripts" / "evaluate_candidate_model.py",
    )


DESCRIPTION = "Backend development with Python and SQL."

SYNTHESIS_USAGE_TOKENS = 1513


class UsageRaw:
    """Minimal raw response carrying provider usage metadata."""

    def __init__(self, total_tokens: int) -> None:
        self.usage_metadata = {
            "input_tokens": total_tokens // 2,
            "output_tokens": total_tokens - total_tokens // 2,
            "total_tokens": total_tokens,
        }

        self.response_metadata = {}


def build_postings(count: int) -> list[dict]:
    return [
        {
            "posting_id": f"adzuna:gb:{7000000 + index}",
            "source_id": str(index),
            "title": "Backend Developer",
            "company": f"Employer {index}",
            "location": "London",
            "country_code": "gb",
            "description": DESCRIPTION,
            "created_at": "2026-12-10T10:00:00Z",
            "retrieved_at": "2026-12-13T12:00:00Z",
            "search_title": "Backend Developer",
            "search_attempt": 0,
        }
        for index in range(count)
    ]


def build_assessment(posting_id: str) -> PostingAssessment:
    return PostingAssessment(
        posting_id=posting_id,
        occupation=ConstraintAssessment(
            status="match",
            evidence="Backend Developer",
            reason="Title matches.",
        ),
        geography=ConstraintAssessment(
            status="match",
            evidence="London",
            reason="Location matches.",
        ),
        seniority=ConstraintAssessment(
            status="not_applicable",
            evidence="",
            reason="Not specified.",
        ),
        work_mode=ConstraintAssessment(
            status="not_applicable",
            evidence="",
            reason="Not specified.",
        ),
        active_vacancy=ConstraintAssessment(
            status="match",
            evidence="Backend development",
            reason="Posting describes an active role.",
        ),
        requirements=[],
    )


def build_skill_extraction(posting_id: str) -> PostingSkillExtraction:
    return PostingSkillExtraction(
        posting_id=posting_id,
        skills=[
            SkillMention(
                name="Python",
                category="technical",
                requirement_level="required",
                evidence=DESCRIPTION,
            ),
        ],
    )


class BatchModel:
    """Analytical double returning valid batches for any batch size."""

    def __init__(self) -> None:
        self.calls = 0

    def with_structured_output(self, schema, **kwargs):
        model = self

        class _Structured:
            def invoke(self, messages):
                model.calls += 1

                payload = json.loads(messages[-1].content)

                posting_ids = [item["posting_id"] for item in payload["postings"]]

                if schema is SkillExtractionBatch:
                    return SkillExtractionBatch(
                        extractions=[
                            build_skill_extraction(posting_id)
                            for posting_id in posting_ids
                        ],
                    )

                return PostingAssessmentBatch(
                    assessments=[
                        build_assessment(posting_id) for posting_id in posting_ids
                    ],
                )

        return _Structured()


class ParseFailureSynthesisModel:
    """Synthesis double: one usage-bearing parse failure, then hard fail.

    Mirrors the observed live benchmark behaviour where a structured
    response failed parsing after real token consumption and the
    production pipeline recovered through the deterministic fallback.
    """

    def __init__(self) -> None:
        self.calls = 0

    def with_structured_output(self, schema, **kwargs):
        model = self

        class _Structured:
            def invoke(self, messages):
                model.calls += 1

                if model.calls == 1:
                    return {
                        "raw": UsageRaw(SYNTHESIS_USAGE_TOKENS),
                        "parsed": None,
                        "parsing_error": "simulated structured parse failure",
                    }

                raise RuntimeError("simulated synthesis provider failure")

        return _Structured()


def parsing_error_invocation(total_tokens: int, schema) -> dict:
    return {
        "schema": schema,
        "result": {
            "raw": UsageRaw(total_tokens),
            "parsed": None,
            "parsing_error": "simulated parse failure",
        },
        "messages": [],
    }


def test_parsing_error_usage_counts_toward_token_totals(evaluation):
    # A failed structured parse consumed real provider tokens; the
    # summary must include them while excluding the batch from the
    # parsed/schema-valid counts.
    invocations = [
        parsing_error_invocation(1227, PostingAssessmentBatch),
    ]

    summary = evaluation.summarize_invocations(invocations, {})

    assert summary["token_usage"]["total_tokens"] == 1227

    assert summary["token_usage"]["responses_reported"] == 1

    assert summary["parsed_batches"] == 0

    assert summary["schema_valid_batches"] == 0

    assert summary["structured_invocations"] == 1


def test_recording_llm_counts_parse_failure_as_failed_request(evaluation):
    class ParseErrorModel:
        def with_structured_output(self, schema, **kwargs):
            class _Structured:
                def invoke(self, messages):
                    return {
                        "raw": UsageRaw(1227),
                        "parsed": None,
                        "parsing_error": "simulated parse failure",
                    }

            return _Structured()

    recorder = evaluation.RecordingLLM(ParseErrorModel())

    structured = recorder.with_structured_output(
        PostingAssessmentBatch,
        method="json_schema",
    )

    structured.invoke([])

    accounting = evaluation.build_accounting(recorder)

    assert accounting["http_attempts"] == 1

    assert accounting["successful_responses"] == 0

    assert accounting["failed_requests"] == 1

    assert accounting["failure_types"] == {"StructuredParsingError": 1}


def test_refresh_merges_synthesis_recorder_without_double_counting(
    evaluation,
):
    relevance = parsing_error_invocation(1000, PostingAssessmentBatch)
    skills = parsing_error_invocation(2000, SkillExtractionBatch)
    synthesis = parsing_error_invocation(1513, DiscretionarySelection)

    class StubRecorder:
        def __init__(self, invocation: dict) -> None:
            self.invocations = [invocation]

            self.attempts = [
                {
                    "outcome": "failed",
                    "error_type": "StructuredParsingError",
                },
            ]

    metrics = {}

    evaluation.refresh_inference_metrics(
        metrics,
        [
            StubRecorder(relevance),
            StubRecorder(skills),
            StubRecorder(synthesis),
        ],
        [None, None, None],
        {},
    )

    assert metrics["inference"]["token_usage"]["total_tokens"] == 4513

    assert metrics["inference"]["request_count"] == 3

    accounting = metrics["invocation_accounting"]

    assert accounting["http_attempts"] == 3

    assert accounting["failed_requests"] == 3

    assert accounting["successful_responses"] == 0

    assert set(metrics["per_model_accounting"]) == {
        "relevance",
        "skills",
        "synthesis",
    }


@pytest.fixture
def frozen_thread(tmp_path, monkeypatch, evaluation):
    """Minimal frozen retrieval artifact tree with six reference verdicts."""

    thread_id = "0f0e0d0c-1111-2222-3333-444455556666"

    artifact_dir = tmp_path / "artifacts" / "retrieval" / thread_id

    artifact_dir.mkdir(parents=True)

    postings = build_postings(6)

    (artifact_dir / "raw_postings.json").write_text(
        json.dumps(postings),
        encoding="utf-8",
    )

    (artifact_dir / "search_plan.json").write_text(
        json.dumps(
            {
                "primary_title": "Backend Developer",
                "title_variants": ["Backend Developer"],
                "location": "London",
                "country_code": "gb",
                "lookback_days": 30,
                "target_postings": 4,
                "minimum_postings": 1,
                "details": [],
            }
        ),
        encoding="utf-8",
    )

    (artifact_dir / "run_notes.json").write_text(
        json.dumps(
            {
                "thread_id": thread_id,
                "request": "Backend Developer in London",
            }
        ),
        encoding="utf-8",
    )

    (artifact_dir / "retrieval_statistics.json").write_text(
        json.dumps(
            {
                "tool_calls": 1,
                "successful_searches": 1,
                "failed_searches": 0,
                "raw_postings_received": 6,
                "normalized_postings": 6,
                "duplicates_removed": 0,
                "unique_postings": 6,
                "relevant_postings": 2,
                "irrelevant_postings": 2,
                "uncertain_postings": 2,
                "completed_assessments": 6,
                "failed_assessments": 0,
                "pending_assessments": 0,
                "broadening_attempts": 0,
                "coverage": "sufficient",
            }
        ),
        encoding="utf-8",
    )

    (artifact_dir / "relevance_inference_statistics.json").write_text(
        json.dumps(
            {
                "estimated_tokens_reserved": 1000,
                "actual_tokens_reported": 700,
                "total_wait_seconds": 0.0,
                "requests_admitted": 2,
                "successful_requests": 2,
                "failed_requests": 0,
                "rate_limit_events": 0,
                "logical_invocations": 2,
                "batch_count": 2,
            }
        ),
        encoding="utf-8",
    )

    (artifact_dir / "relevance_decisions.json").write_text(
        json.dumps(
            [
                {"posting_id": posting["posting_id"], "verdict": "relevant"}
                for posting in postings
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)

    return thread_id


def install_offline_doubles(monkeypatch, evaluation):
    """Provider-boundary doubles with an unlimited shared limiter."""

    relevance_model = BatchModel()
    skill_model = BatchModel()
    synthesis_model = ParseFailureSynthesisModel()

    monkeypatch.setattr(
        evaluation,
        "create_relevance_llm",
        lambda settings: relevance_model,
    )

    monkeypatch.setattr(
        evaluation,
        "create_skill_llm",
        lambda settings: skill_model,
    )

    monkeypatch.setattr(
        evaluation,
        "create_synthesis_llm",
        lambda settings: synthesis_model,
    )

    def fast_controller(settings, limiter=None, model_name=None):
        return InferenceController(
            settings,
            limiter
            or RateLimiter(
                tokens_per_minute=10**9,
                requests_per_minute=10**9,
            ),
            model_name=model_name,
        )

    monkeypatch.setattr(evaluation, "InferenceController", fast_controller)

    return relevance_model, skill_model, synthesis_model


def test_benchmark_metrics_include_synthesis_and_failed_parse_usage(
    frozen_thread,
    monkeypatch,
    tmp_path,
    evaluation,
):
    relevance_model, skill_model, synthesis_model = install_offline_doubles(
        monkeypatch,
        evaluation,
    )

    exit_code = evaluation.main(
        [
            "--stage",
            "benchmark",
            "--thread-id",
            frozen_thread,
            "--model",
            "qwen/qwen3.8-27b",
            "--skill-model",
            "openai/gpt-oss-20b",
            "--synthesis-model",
            "openai/gpt-oss-120b",
            "--live",
        ],
    )

    assert exit_code == 0

    results = sorted(
        (tmp_path / "artifacts" / "evaluation").rglob("evaluation_result.json"),
    )

    result = json.loads(results[0].read_text(encoding="utf-8"))

    # The usage-bearing failed synthesis parse counts toward total
    # actual tokens exactly once.
    assert result["inference"]["token_usage"]["total_tokens"] == SYNTHESIS_USAGE_TOKENS

    assert result["inference"]["token_usage"]["responses_reported"] == 1

    # The parse failure is a failed request; the retry's hard
    # failure is the second failed attempt.
    accounting = result["invocation_accounting"]

    assert accounting["failed_requests"] == 2

    assert accounting["successful_responses"] >= 1

    assert set(accounting["failure_types"]) == {
        "StructuredParsingError",
        "RuntimeError",
    }

    assert "synthesis" in result["per_model_accounting"]

    # Synthesis stage telemetry is persisted for auditability.
    synthesis_stats = sorted(
        (tmp_path / "artifacts" / "evaluation").rglob(
            "synthesis_inference_statistics.json",
        ),
    )

    assert len(synthesis_stats) == 1

    # The pipeline recovered through the verified deterministic
    # fallback: acceptance reflects the recovered failures honestly
    # (pass with recovery), and the accounting fix does not mask them.
    assert result["acceptance"]["verdict"] == "PASSED_WITH_RECOVERY"

    assert result["execution_status"] == "complete"

    assert result["brief_verification"]["verified"] is True

    assert result["synthesis_fallback_used"] is True
