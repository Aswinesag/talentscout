"""Candidate model evaluation utility tests (Qwen evaluation, Task F)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from talent_scout.processing.inference_controller import InferenceController
from talent_scout.processing.rate_limiter import (
    InferenceWaitExceeded,
    RateLimiter,
)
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


def load_evaluation_module():
    script = (
        Path(__file__).resolve().parents[2] / "scripts" / "evaluate_candidate_model.py"
    )

    spec = importlib.util.spec_from_file_location(
        "evaluate_candidate_model",
        script,
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules.setdefault("evaluate_candidate_model", module)

    spec.loader.exec_module(module)

    return module


@pytest.fixture(scope="module")
def evaluation():
    return load_evaluation_module()


VERDICT_CLASSES = {
    "relevant": 2,
    "irrelevant": 2,
    "uncertain": 2,
}

DESCRIPTION = "Python and SQL backend development."


def build_postings(count: int) -> list[dict]:
    postings = []

    for index in range(count):
        postings.append(
            {
                "posting_id": f"adzuna:gb:{6000000 + index}",
                "source_id": str(index),
                "title": "Backend Developer",
                "company": f"Employer {index}",
                "location": "London",
                "country_code": "gb",
                "description": DESCRIPTION,
                "created_at": "2026-12-01T12:00:00Z",
                "retrieved_at": "2026-12-13T12:00:00Z",
                "search_title": "Backend Developer",
                "search_attempt": 0,
            }
        )

    return postings


@pytest.fixture
def frozen_thread(tmp_path, monkeypatch, evaluation):
    """Build a minimal frozen retrieval artifact tree with references."""

    thread_id = "0f0e0d0c-1111-2222-3333-444455556666"

    artifact_dir = tmp_path / "artifacts" / "retrieval" / thread_id

    artifact_dir.mkdir(parents=True)

    postings = build_postings(sum(VERDICT_CLASSES.values()))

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

    reference = {}

    verdicts = [
        verdict for verdict, total in VERDICT_CLASSES.items() for _ in range(total)
    ]

    for posting, verdict in zip(postings, verdicts, strict=True):
        reference[posting["posting_id"]] = verdict

    (artifact_dir / "relevance_decisions.json").write_text(
        json.dumps(
            [
                {
                    "posting_id": posting_id,
                    "verdict": verdict,
                }
                for posting_id, verdict in reference.items()
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)

    return thread_id


def fast_controller(settings) -> InferenceController:
    return InferenceController(
        settings,
        RateLimiter(
            tokens_per_minute=10**9,
            requests_per_minute=10**9,
        ),
    )


class FakeCandidateLLM:
    """Deterministic candidate-model double at the provider boundary."""

    def __init__(self, script=None, *, drop_last=False):
        self.script = list(script or [])
        self.drop_last = drop_last
        self.calls = 0
        self.attempts = []

    def with_structured_output(self, schema, **kwargs):
        recorder = self

        class _Structured:
            def invoke(self, messages):
                recorder.calls += 1

                if recorder.script:
                    result = recorder.script.pop(0)

                    if isinstance(result, Exception):
                        recorder.attempts.append(
                            {
                                "outcome": "failed",
                                "error_type": type(result).__name__,
                            },
                        )

                        raise result

                    recorder.attempts.append(
                        {
                            "outcome": "success",
                            "error_type": None,
                        },
                    )

                    return result

                recorder.attempts.append(
                    {
                        "outcome": "success",
                        "error_type": None,
                    },
                )

                payload = json.loads(messages[-1].content)

                posting_ids = [item["posting_id"] for item in payload["postings"]]

                if schema is SkillExtractionBatch:
                    return SkillExtractionBatch(
                        extractions=[
                            build_skill_extraction(posting_id)
                            for posting_id in posting_ids
                        ],
                    )

                assessments = [
                    build_assessment(posting_id) for posting_id in posting_ids
                ]

                if recorder.drop_last and assessments:
                    assessments = assessments[:-1]

                return PostingAssessmentBatch(assessments=assessments)

        return _Structured()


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
            SkillMention(
                name="SQL",
                category="technical",
                requirement_level="required",
                evidence=DESCRIPTION,
            ),
        ],
    )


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
            reason="Seniority not specified.",
        ),
        work_mode=ConstraintAssessment(
            status="not_applicable",
            evidence="",
            reason="Work mode not specified.",
        ),
        active_vacancy=ConstraintAssessment(
            status="match",
            evidence=DESCRIPTION,
            reason="Active description present.",
        ),
        requirements=[],
    )


def install_live_doubles(monkeypatch, evaluation, llm):
    monkeypatch.setattr(
        evaluation,
        "create_relevance_llm",
        lambda settings: llm,
    )

    monkeypatch.setattr(
        evaluation,
        "create_llm",
        lambda settings: llm,
    )

    monkeypatch.setattr(
        evaluation,
        "InferenceController",
        fast_controller,
    )


def load_result(tmp_path, evaluation) -> dict:
    results = sorted(
        (tmp_path / "artifacts" / "evaluation").rglob(
            "evaluation_result.json",
        ),
    )

    assert len(results) == 1

    return json.loads(results[0].read_text(encoding="utf-8"))


def test_default_candidate_model_selection(evaluation):
    assert evaluation.CANDIDATE_MODEL_DEFAULT == "qwen/qwen3.8-27b"

    assert evaluation.FROZEN_THREAD_DEFAULT == ("e3dbd28b-036c-4e41-95ed-9d1ed64ffc99")


def test_dry_run_is_default_and_never_calls_provider(
    frozen_thread,
    monkeypatch,
    evaluation,
    capsys,
):
    def fail(*args, **kwargs):
        raise AssertionError("Provider factory called during dry-run.")

    monkeypatch.setattr(evaluation, "create_relevance_llm", fail)

    exit_code = evaluation.main(
        ["--stage", "compatibility", "--thread-id", frozen_thread],
    )

    assert exit_code == 0

    output = capsys.readouterr().out

    assert "Provider requests issued: 0 (dry-run)" in output

    assert "Acceptance: NOT_EVALUATED" in output


def test_live_uses_candidate_model_override(
    frozen_thread,
    monkeypatch,
    evaluation,
):
    seen = {}

    def factory(settings):
        seen["relevance_model"] = settings.relevance_model

        return FakeCandidateLLM()

    monkeypatch.setattr(evaluation, "create_relevance_llm", factory)

    monkeypatch.setattr(
        evaluation,
        "create_llm",
        lambda settings: seen.setdefault("orchestration", settings),
    )

    monkeypatch.setattr(evaluation, "InferenceController", fast_controller)

    exit_code = evaluation.main(
        [
            "--stage",
            "compatibility",
            "--thread-id",
            frozen_thread,
            "--model",
            "qwen/qwen3.8-27b",
            "--live",
        ],
    )

    assert exit_code == 0

    assert seen["relevance_model"] == "qwen/qwen3.8-27b"


def test_compatibility_live_acceptance(
    frozen_thread,
    monkeypatch,
    tmp_path,
    evaluation,
):
    install_live_doubles(monkeypatch, evaluation, FakeCandidateLLM())

    exit_code = evaluation.main(
        ["--stage", "compatibility", "--thread-id", frozen_thread, "--live"],
    )

    assert exit_code == 0

    result = load_result(tmp_path, evaluation)

    assert result["acceptance"]["verdict"] == "PASSED"

    assert result["mode"] == "live"

    assert result["posting_count"] == 3

    assert result["relevance"]["completed"] == 3

    assert result["relevance"]["failed_ids"] == []

    assert result["inference"]["parsed_batches"] == 1

    assert result["inference"]["identity_mismatch_count"] == 0

    assert result["inference"]["evidence_accepted"] >= 6

    assert result["inference"]["evidence_rejected"] == 0

    # The all-match double necessarily disagrees with the frozen
    # irrelevant and uncertain references; disagreements are
    # documented, never silently accepted.
    disagreements = result["reference_disagreements"]

    assert {item["reference_verdict"] for item in disagreements} == {
        "irrelevant",
        "uncertain",
    }


def test_stage_sample_limits(
    frozen_thread,
    monkeypatch,
    evaluation,
    capsys,
):
    evaluation.main(
        ["--stage", "compatibility", "--thread-id", frozen_thread],
    )

    output = capsys.readouterr().out

    assert "postings    : 3" in output

    evaluation.main(
        ["--stage", "quality", "--thread-id", frozen_thread],
    )

    output = capsys.readouterr().out

    assert "postings    : 6" in output

    evaluation.main(
        ["--stage", "benchmark", "--thread-id", frozen_thread],
    )

    output = capsys.readouterr().out

    assert "postings    : 6" in output


def test_subset_selection_is_deterministic(frozen_thread, evaluation):
    workload = evaluation.benchmark.load_frozen_workload(frozen_thread)

    reference = evaluation.load_reference_verdicts(frozen_thread)

    first = evaluation.select_subset(
        workload["postings"],
        reference,
        "quality",
    )

    second = evaluation.select_subset(
        workload["postings"],
        reference,
        "quality",
    )

    assert first == second

    verdicts = [reference[posting.posting_id] for posting in first]

    assert verdicts == [
        "relevant",
        "relevant",
        "irrelevant",
        "irrelevant",
        "uncertain",
        "uncertain",
    ]


def test_missing_reference_class_rejected(
    frozen_thread,
    tmp_path,
    evaluation,
):
    artifact_dir = tmp_path / "artifacts" / "retrieval" / frozen_thread

    decisions = json.loads(
        (artifact_dir / "relevance_decisions.json").read_text(
            encoding="utf-8",
        ),
    )

    filtered = [record for record in decisions if record["verdict"] != "uncertain"]

    (artifact_dir / "relevance_decisions.json").write_text(
        json.dumps(filtered),
        encoding="utf-8",
    )

    workload = evaluation.benchmark.load_frozen_workload(frozen_thread)

    reference = evaluation.load_reference_verdicts(frozen_thread)

    with pytest.raises(ValueError, match="lacks reference postings"):
        evaluation.select_subset(
            workload["postings"],
            reference,
            "compatibility",
        )


def test_frozen_dataset_integrity(
    frozen_thread,
    tmp_path,
    evaluation,
):
    artifact_dir = tmp_path / "artifacts" / "retrieval" / frozen_thread

    (artifact_dir / "search_plan.json").unlink()

    with pytest.raises(FileNotFoundError, match="search_plan"):
        evaluation.benchmark.load_frozen_workload(frozen_thread)


def test_provider_cooldown_stops_evaluation(
    frozen_thread,
    monkeypatch,
    tmp_path,
    evaluation,
):
    llm = FakeCandidateLLM(
        script=[InferenceWaitExceeded("Cooldown 1558.00s exceeds 300.00s")],
    )

    install_live_doubles(monkeypatch, evaluation, llm)

    exit_code = evaluation.main(
        ["--stage", "compatibility", "--thread-id", frozen_thread, "--live"],
    )

    assert exit_code == 2

    result = load_result(tmp_path, evaluation)

    stopped = (result.get("stopped_reason") or "").casefold()

    assert (
        "wait budget" in stopped or "wait_budget" in stopped or "cooldown" in stopped
    ), (
        "Provider wait-budget exhaustion must be recorded as the "
        f"stop reason; got: {result.get('stopped_reason')!r}"
    )

    assert result["acceptance"]["verdict"] == "FAILED"

    assert result["relevance"]["completed"] == 0


def test_incomplete_batch_is_limited_not_failed(
    frozen_thread,
    monkeypatch,
    tmp_path,
    evaluation,
):
    install_live_doubles(
        monkeypatch,
        evaluation,
        FakeCandidateLLM(drop_last=True),
    )

    exit_code = evaluation.main(
        ["--stage", "compatibility", "--thread-id", frozen_thread, "--live"],
    )

    assert exit_code == 1

    result = load_result(tmp_path, evaluation)

    assert result["acceptance"]["verdict"] == "LIMITED"

    assert result["limited_reason"], (
        "Incomplete coverage without a genuine halt must be reported "
        "as a limited evaluation, not a failure or acceptance."
    )

    assert result["relevance"]["pending_ids"], (
        "Unresolved posting must remain pending, not be invented."
    )


def test_evaluation_artifacts_are_isolated(
    frozen_thread,
    monkeypatch,
    tmp_path,
    evaluation,
):
    artifact_dir = tmp_path / "artifacts" / "retrieval" / frozen_thread

    before = {path.name: path.read_bytes() for path in artifact_dir.iterdir()}

    install_live_doubles(monkeypatch, evaluation, FakeCandidateLLM())

    exit_code = evaluation.main(
        ["--stage", "compatibility", "--thread-id", frozen_thread, "--live"],
    )

    assert exit_code == 0

    assert not (tmp_path / "artifacts" / "benchmarks").exists()

    assert not (tmp_path / "artifacts" / "briefs").exists()

    after = {path.name: path.read_bytes() for path in artifact_dir.iterdir()}

    assert before == after

    result = load_result(tmp_path, evaluation)

    model_slug = result["model_id"].replace("/", "_")

    assert (
        tmp_path / "artifacts" / "evaluation" / model_slug / "compatibility"
    ).is_dir()


def test_metric_accounting_shape(
    frozen_thread,
    monkeypatch,
    tmp_path,
    evaluation,
):
    install_live_doubles(monkeypatch, evaluation, FakeCandidateLLM())

    evaluation.main(
        ["--stage", "quality", "--thread-id", frozen_thread, "--live"],
    )

    result = load_result(tmp_path, evaluation)

    inference = result["inference"]

    # Two relevance batches for six postings plus three skill
    # batches for the six postings the double classifies as
    # relevant (skill_batch_size=2).
    assert inference["structured_invocations"] == 5

    assert inference["request_count"] == 5

    assert inference["parsed_batches"] == 5

    assert inference["schema_valid_batches"] == 5

    assert inference["token_usage"]["responses_reported"] == 0, (
        "Fake provider reports no usage; totals must stay zero."
    )

    assert inference["evidence_accepted"] > 0

    skills = result["skills"]

    assert skills["expected"] == 6

    assert skills["completed"] == 6

    assert result["relevance"]["classifications"] == {
        "relevant": 6,
    }


def test_reference_disagreements_are_recorded(
    frozen_thread,
    monkeypatch,
    tmp_path,
    evaluation,
):
    class DisagreeingLLM(FakeCandidateLLM):
        def with_structured_output(self, schema, **kwargs):
            inner = super().with_structured_output(schema, **kwargs)

            class _Structured:
                def invoke(self, messages):
                    batch = inner.invoke(messages)

                    assessments = list(batch.assessments)

                    # Flip the first (previously relevant) posting
                    # to irrelevant to force a documented
                    # disagreement with the frozen reference.
                    first = assessments[0]

                    assessments[0] = first.model_copy(
                        update={
                            "occupation": ConstraintAssessment(
                                status="mismatch",
                                evidence="Sales Director",
                                reason="Different occupation.",
                            ),
                        },
                    )

                    return PostingAssessmentBatch(
                        assessments=assessments,
                    )

            return _Structured()

    install_live_doubles(
        monkeypatch,
        evaluation,
        DisagreeingLLM(),
    )

    exit_code = evaluation.main(
        ["--stage", "compatibility", "--thread-id", frozen_thread, "--live"],
    )

    result = load_result(tmp_path, evaluation)

    assert exit_code == 0

    disagreements = result["reference_disagreements"]

    assert disagreements, "Disagreement must be documented for review."

    flipped = [
        item
        for item in disagreements
        if item["reference_verdict"] == "relevant"
        and item["evaluated_verdict"] != "relevant"
    ]

    assert flipped, (
        "The flipped relevant posting must be documented as a "
        "classification disagreement."
    )

    assert all(
        set(item)
        >= {
            "posting_id",
            "reference_verdict",
            "evaluated_verdict",
            "evaluated_reason",
        }
        for item in disagreements
    )


def http_400_error():
    """Real provider exception shape for a rejected batch request."""

    import httpx
    from groq import APIStatusError

    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
    )

    response = httpx.Response(
        400,
        request=request,
    )

    return APIStatusError(
        "Provider request rejected.",
        response=response,
        body=None,
    )


def test_recovered_http_400_reports_pass_with_recovery(
    frozen_thread,
    monkeypatch,
    tmp_path,
    evaluation,
):
    """A rejected batch recovered by bounded adaptive splitting.

    The Stage 1 live run recorded exactly this shape: one planned
    batch of three, one failed HTTP 400 request, then two successful
    split responses completing all three assessments. Successful
    bounded recovery must never be reported as a stopping condition.
    """

    llm = FakeCandidateLLM(script=[http_400_error()])

    install_live_doubles(monkeypatch, evaluation, llm)

    exit_code = evaluation.main(
        ["--stage", "compatibility", "--thread-id", frozen_thread, "--live"],
    )

    assert exit_code == 0

    result = load_result(tmp_path, evaluation)

    assert result["acceptance"]["verdict"] == "PASSED_WITH_RECOVERY"

    assert result["acceptance"]["failures"] == []

    assert not result["stopped_reason"], (
        "Successful adaptive recovery must not be recorded as a "
        "genuine stopping condition."
    )

    assert not result["limited_reason"]

    assert result["relevance"]["completed"] == 3

    assert result["relevance"]["failed_ids"] == []

    assert result["relevance"]["pending_ids"] == []

    accounting = result["invocation_accounting"]

    assert accounting["planned_batches"] == 1

    assert accounting["http_attempts"] == 3

    assert accounting["successful_responses"] == 2

    assert accounting["failed_requests"] == 1

    assert accounting["failure_types"] == {"APIStatusError": 1}


def test_invocation_accounting_reconciles_on_clean_run(
    frozen_thread,
    monkeypatch,
    tmp_path,
    evaluation,
):
    install_live_doubles(monkeypatch, evaluation, FakeCandidateLLM())

    exit_code = evaluation.main(
        ["--stage", "compatibility", "--thread-id", frozen_thread, "--live"],
    )

    assert exit_code == 0

    result = load_result(tmp_path, evaluation)

    assert result["acceptance"]["verdict"] == "PASSED"

    accounting = result["invocation_accounting"]

    assert accounting["planned_batches"] == 1

    assert accounting["http_attempts"] == 1

    assert accounting["successful_responses"] == 1

    assert accounting["failed_requests"] == 0

    assert accounting["failure_types"] == {}

    assert (
        accounting["successful_responses"] + accounting["failed_requests"]
        == accounting["http_attempts"]
    )

    output_dirs = sorted(
        (tmp_path / "artifacts" / "evaluation").rglob(
            "relevance_inference_statistics.json",
        ),
    )

    assert output_dirs, (
        "Per-stage inference statistics must be persisted so token "
        "reservations can be reconciled against reported usage."
    )

    statistics = json.loads(output_dirs[0].read_text(encoding="utf-8"))

    assert statistics["successful_batches"] == 1

    assert statistics["failed_batches"] == 0

    assert statistics["attempted_batches"] == 1

    assert statistics["planned_batches"] == 1


def test_empty_skill_responses_are_not_identity_mismatches(
    frozen_thread,
    monkeypatch,
    tmp_path,
    evaluation,
):
    """Stage 2 failure mode: schema-valid but empty extractions.

    The Stage 2 live run recorded four HTTP-200, schema-valid skill
    responses whose parsed extractions list was empty. Those are
    semantic failures that production validation rejects -- they must
    be reported as empty structured responses, not as posting
    identity mismatches, and must still fail acceptance.
    """

    class EmptySkillLLM(FakeCandidateLLM):
        def with_structured_output(self, schema, **kwargs):
            if schema is SkillExtractionBatch:
                recorder = self

                class _EmptySkills:
                    def invoke(self, messages):
                        recorder.calls += 1

                        recorder.attempts.append(
                            {
                                "outcome": "success",
                                "error_type": None,
                            },
                        )

                        return SkillExtractionBatch(extractions=[])

                return _EmptySkills()

            return super().with_structured_output(schema, **kwargs)

    install_live_doubles(monkeypatch, evaluation, EmptySkillLLM())

    exit_code = evaluation.main(
        ["--stage", "quality", "--thread-id", frozen_thread, "--live"],
    )

    assert exit_code == 1

    result = load_result(tmp_path, evaluation)

    assert result["acceptance"]["verdict"] == "FAILED"

    assert result["inference"]["empty_response_batches"] > 0

    assert result["inference"]["identity_mismatch_count"] == 0

    failures = result["acceptance"]["failures"]

    assert any("empty structured responses" in item for item in failures), failures

    assert not any("identity inconsistencies" in item for item in failures)

    assert result["skills"]["completed"] < result["skills"]["expected"]


def install_hybrid_doubles(
    monkeypatch,
    evaluation,
    relevance_llm,
    skill_llm,
    synthesis_llm=None,
):
    """Provider doubles for explicit hybrid model profiles."""

    monkeypatch.setattr(
        evaluation,
        "create_relevance_llm",
        lambda settings: relevance_llm,
    )

    monkeypatch.setattr(
        evaluation,
        "create_skill_llm",
        lambda settings: skill_llm,
    )

    if synthesis_llm is not None:
        monkeypatch.setattr(
            evaluation,
            "create_synthesis_llm",
            lambda settings: synthesis_llm,
        )

    def hybrid_controller(settings, limiter=None, model_name=None):
        return InferenceController(
            settings,
            limiter
            or RateLimiter(
                tokens_per_minute=10**9,
                requests_per_minute=10**9,
            ),
            model_name=model_name,
        )

    monkeypatch.setattr(evaluation, "InferenceController", hybrid_controller)


def test_hybrid_skill_model_override_is_honored(
    frozen_thread,
    monkeypatch,
    tmp_path,
    evaluation,
):
    """Hybrid quality profile: candidate relevance, override skills."""

    relevance_llm = FakeCandidateLLM()
    skill_llm = FakeCandidateLLM()

    install_hybrid_doubles(
        monkeypatch,
        evaluation,
        relevance_llm,
        skill_llm,
    )

    seen = {}

    def skill_factory(settings):
        seen["skill_model"] = settings.skill_model

        return skill_llm

    monkeypatch.setattr(evaluation, "create_skill_llm", skill_factory)

    exit_code = evaluation.main(
        [
            "--stage",
            "quality",
            "--thread-id",
            frozen_thread,
            "--model",
            "qwen/qwen3.8-27b",
            "--skill-model",
            "openai/gpt-oss-20b",
            "--live",
        ],
    )

    assert exit_code == 0

    assert seen["skill_model"] == "openai/gpt-oss-20b"

    assert relevance_llm.calls > 0

    assert skill_llm.calls > 0

    result = load_result(tmp_path, evaluation)

    assert result["skill_model_id"] == "openai/gpt-oss-20b"

    assert result["model_profile"]["relevance"] == "qwen/qwen3.8-27b"

    assert result["model_profile"]["skills"] == "openai/gpt-oss-20b"

    assert result["skills"]["completed"] == 6

    assert result["acceptance"]["verdict"] == "PASSED"


def test_hybrid_artifacts_are_profile_isolated(
    frozen_thread,
    monkeypatch,
    tmp_path,
    evaluation,
):
    install_hybrid_doubles(
        monkeypatch,
        evaluation,
        FakeCandidateLLM(),
        FakeCandidateLLM(),
    )

    evaluation.main(
        [
            "--stage",
            "quality",
            "--thread-id",
            frozen_thread,
            "--skill-model",
            "openai/gpt-oss-20b",
            "--live",
        ],
    )

    result = load_result(tmp_path, evaluation)

    output_dir = result["output_dir"].replace("\\", "/")

    assert "+skill-openai_gpt-oss-20b" in output_dir

    assert (tmp_path / "artifacts" / "evaluation").exists()


def test_hybrid_per_model_accounting_reconciles(
    frozen_thread,
    monkeypatch,
    tmp_path,
    evaluation,
):
    relevance_llm = FakeCandidateLLM()
    skill_llm = FakeCandidateLLM()

    install_hybrid_doubles(
        monkeypatch,
        evaluation,
        relevance_llm,
        skill_llm,
    )

    evaluation.main(
        [
            "--stage",
            "quality",
            "--thread-id",
            frozen_thread,
            "--skill-model",
            "openai/gpt-oss-20b",
            "--live",
        ],
    )

    result = load_result(tmp_path, evaluation)

    per_model = result["per_model_accounting"]

    assert set(per_model) == {"relevance", "skills"}

    relevance_attempts = per_model["relevance"]["http_attempts"]
    skill_attempts = per_model["skills"]["http_attempts"]

    assert relevance_attempts == len(relevance_llm.attempts)
    assert skill_attempts == len(skill_llm.attempts)

    combined = result["invocation_accounting"]

    assert combined["http_attempts"] == relevance_attempts + skill_attempts

    assert combined["successful_responses"] == (
        per_model["relevance"]["successful_responses"]
        + per_model["skills"]["successful_responses"]
    )

    # Relevance and skill invocations must never be double-counted.
    assert combined["http_attempts"] == result["inference"]["request_count"]


def test_single_candidate_mode_keeps_legacy_behavior(
    frozen_thread,
    monkeypatch,
    tmp_path,
    evaluation,
):
    """Without overrides the candidate performs skills extraction."""

    candidate = FakeCandidateLLM()

    def fail_skill_factory(settings):
        raise AssertionError(
            "create_skill_llm must not be called in single-candidate mode."
        )

    monkeypatch.setattr(evaluation, "create_skill_llm", fail_skill_factory)

    install_live_doubles(monkeypatch, evaluation, candidate)

    exit_code = evaluation.main(
        [
            "--stage",
            "quality",
            "--thread-id",
            frozen_thread,
            "--model",
            "qwen/qwen3.8-27b",
            "--live",
        ],
    )

    assert exit_code == 0

    result = load_result(tmp_path, evaluation)

    assert result["skill_model_id"] == "qwen/qwen3.8-27b"

    assert "skills" not in result["per_model_accounting"]

    assert "+skill-" not in result["output_dir"].replace("\\", "/")


def test_hybrid_synthesis_override_is_honored(
    frozen_thread,
    monkeypatch,
    tmp_path,
    evaluation,
):
    """Benchmark synthesis uses the explicit synthesis model only."""

    synthesis_llm = FakeCandidateLLM()

    install_hybrid_doubles(
        monkeypatch,
        evaluation,
        FakeCandidateLLM(),
        FakeCandidateLLM(),
        synthesis_llm,
    )

    seen = {}

    def synthesis_factory(settings):
        seen["synthesis_model"] = settings.synthesis_model

        return synthesis_llm

    monkeypatch.setattr(evaluation, "create_synthesis_llm", synthesis_factory)

    def fail_orchestration(settings):
        raise AssertionError(
            "create_llm must not be used when a synthesis override is set."
        )

    monkeypatch.setattr(evaluation, "create_llm", fail_orchestration)

    evaluation.main(
        [
            "--stage",
            "benchmark",
            "--thread-id",
            frozen_thread,
            "--synthesis-model",
            "openai/gpt-oss-120b",
            "--live",
        ],
    )

    assert seen["synthesis_model"] == "openai/gpt-oss-120b"

    result = load_result(tmp_path, evaluation)

    assert result["synthesis_model_id"] == "openai/gpt-oss-120b"

    assert result["model_profile"]["synthesis"] == "openai/gpt-oss-120b"

    assert "+synthesis-" in result["output_dir"].replace("\\", "/")


def test_hybrid_dry_run_never_calls_providers(
    frozen_thread,
    monkeypatch,
    evaluation,
    capsys,
):
    def fail(*args, **kwargs):
        raise AssertionError("Provider factory called during dry-run.")

    monkeypatch.setattr(evaluation, "create_relevance_llm", fail)
    monkeypatch.setattr(evaluation, "create_skill_llm", fail)
    monkeypatch.setattr(evaluation, "create_synthesis_llm", fail)
    monkeypatch.setattr(evaluation, "create_llm", fail)

    exit_code = evaluation.main(
        [
            "--stage",
            "quality",
            "--thread-id",
            frozen_thread,
            "--skill-model",
            "openai/gpt-oss-20b",
            "--synthesis-model",
            "openai/gpt-oss-120b",
        ],
    )

    assert exit_code == 0

    output = capsys.readouterr().out

    assert "Provider requests issued: 0 (dry-run)" in output

    assert "skill model : openai/gpt-oss-20b" in output

    assert "synthesis   : openai/gpt-oss-120b" in output
