"""Benchmark harness integration tests (Phase 5.2F)."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def load_benchmark_module():
    script = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_inference.py"

    spec = importlib.util.spec_from_file_location(
        "benchmark_inference",
        script,
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules.setdefault("benchmark_inference", module)

    spec.loader.exec_module(module)

    return module


@pytest.fixture(scope="module")
def benchmark():
    return load_benchmark_module()


@pytest.fixture
def frozen_thread(tmp_path, monkeypatch):
    """Build a minimal frozen retrieval artifact tree."""

    thread_id = "0f0e0d0c-1111-2222-3333-444455556666"

    artifact_dir = tmp_path / "artifacts" / "retrieval" / thread_id

    artifact_dir.mkdir(parents=True)

    postings = [
        {
            "posting_id": f"adzuna:gb:{i}",
            "source_id": str(i),
            "title": "Backend Developer",
            "company": f"Employer {i}",
            "location": "London",
            "country_code": "gb",
            "description": "Python and SQL backend development.",
            "created_at": "2026-12-01T12:00:00Z",
            "retrieved_at": "2026-12-13T12:00:00Z",
            "search_title": "Backend Developer",
            "search_attempt": 0,
        }
        for i in range(3)
    ]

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
                "target_postings": 2,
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
                "raw_postings_received": 5,
                "normalized_postings": 5,
                "duplicates_removed": 0,
                "unique_postings": 3,
                "relevant_postings": 1,
                "irrelevant_postings": 1,
                "uncertain_postings": 1,
                "completed_assessments": 3,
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
                "total_wait_seconds": 12.5,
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

    monkeypatch.chdir(tmp_path)

    return thread_id


def test_frozen_dataset_validation(frozen_thread, benchmark):
    workload = benchmark.load_frozen_workload(frozen_thread)

    assert len(workload["postings"]) == 3
    assert workload["request"] == "Backend Developer in London"
    assert workload["plan"].primary_title == "Backend Developer"


def test_duplicate_postings_rejected(
    tmp_path,
    monkeypatch,
    frozen_thread,
    benchmark,
):
    artifact_dir = tmp_path / "artifacts" / "retrieval" / frozen_thread

    postings = json.loads(
        (artifact_dir / "raw_postings.json").read_text(encoding="utf-8")
    )

    postings.append(dict(postings[0]))

    (artifact_dir / "raw_postings.json").write_text(
        json.dumps(postings),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        benchmark.load_frozen_workload(frozen_thread)


def test_missing_artifacts_fail_with_actionable_error(
    tmp_path,
    monkeypatch,
    benchmark,
):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError):
        benchmark.load_frozen_workload("0f0e0d0c-1111-2222-3333-444455556666")


def test_dry_run_makes_zero_provider_calls(
    frozen_thread,
    monkeypatch,
    benchmark,
):
    def forbidden(*args, **kwargs):
        raise AssertionError("Dry-run must not create provider clients.")

    monkeypatch.setattr(benchmark, "create_relevance_llm", forbidden)

    assert benchmark.main(["--thread-id", frozen_thread, "--dry-run"]) == 0


def test_live_requires_explicit_authorization(
    frozen_thread,
    monkeypatch,
    benchmark,
):
    def forbidden(*args, **kwargs):
        raise AssertionError("Dry-run must not create provider clients.")

    monkeypatch.setattr(benchmark, "create_relevance_llm", forbidden)

    # Without --live the benchmark never enters the live path.
    assert benchmark.main(["--thread-id", frozen_thread]) == 0


def test_existing_benchmark_artifacts_not_overwritten(
    tmp_path,
    monkeypatch,
    frozen_thread,
    benchmark,
):
    benchmark_dir = tmp_path / "artifacts" / "benchmarks"

    benchmark_dir.mkdir(parents=True)

    existing = benchmark_dir / f"{frozen_thread}_20260101T000000"

    existing.mkdir()

    existing.joinpath("measured_metrics.json").write_text("{}", encoding="utf-8")

    frozen_clock = SimpleNamespace(
        now=lambda tz=None: SimpleNamespace(strftime=lambda fmt: "20260101T000000")
    )

    monkeypatch.setattr(benchmark, "datetime", frozen_clock)

    with pytest.raises(FileExistsError):
        benchmark.benchmark_directory(frozen_thread)

    # The pre-existing artifact is untouched.
    assert existing.joinpath("measured_metrics.json").read_text() == "{}"


def test_baseline_comparison_calculated_correctly(benchmark):
    baseline = {
        "estimated_tokens_reserved": 39316,
        "actual_tokens_reported": 23773,
        "total_wait_seconds": 407.265,
        "logical_invocations": 8,
    }

    measured = {
        "reserved_tokens": 28196,
        "actual_tokens_reported": 19000,
        "admission_waiting_seconds": 12.5,
        "logical_invocations": 7,
    }

    comparison = benchmark.build_comparison(baseline, measured)

    assert comparison["relevance_reserved_tokens"] == {
        "baseline": 39316,
        "measured": 28196,
    }

    assert comparison["relevance_actual_tokens"]["measured"] == 19000

    assert comparison["relevance_admission_waiting_seconds"]["baseline"] == 407.265

    assert comparison["relevance_invocations"]["measured"] == 7

    # The comparison explicitly discloses that the historical
    # baseline includes retrieval.
    assert "retrieval" in comparison["disclosure"]


def test_failed_verification_prevents_successful_verdict(
    tmp_path,
    frozen_thread,
    benchmark,
):
    bench_dir = tmp_path / "bench"
    bench_dir.mkdir()

    class StubController:
        def stage_statistics(self, task):
            return {
                "reserved_tokens": 0,
                "actual_tokens_reported": 0,
                "admission_waiting_seconds": 0.0,
                "logical_invocations": 0,
            }

        def statistics(self):
            return {}

    intelligence = SimpleNamespace(
        model_dump=lambda mode=None: {},
    )

    result = benchmark.export_benchmark_artifacts(
        bench_dir=bench_dir,
        workload={
            "thread_id": frozen_thread,
            "request": "Backend Developer in London",
            "baseline_relevance": {},
            "postings": [],
            "plan": SimpleNamespace(
                model_dump=lambda mode=None: {},
            ),
            "retrieval_statistics": {},
        },
        settings=benchmark.get_settings(),
        mode="conservative",
        controller=StubController(),
        decisions=[],
        skill_assessments=[],
        intelligence=intelligence,
        brief_result={
            "hiring_brief": {"narrative": "text"},
            "brief_verification": {"verified": False},
            "synthesis_statistics": {"fallback_used": False},
        },
        timings={
            "relevance_stage_seconds": 0.0,
            "skills_stage_seconds": 0.0,
            "synthesis_stage_seconds": 0.0,
            "total_inference_seconds": 0.0,
        },
    )

    assert result == 1


def test_missing_usage_represented_accurately(benchmark):
    comparison = benchmark.build_comparison(
        {"actual_tokens_reported": None},
        {"actual_tokens_reported": 0},
    )

    # An unavailable baseline value stays explicitly None; it is
    # never reported as measured zero consumption.
    assert comparison["relevance_actual_tokens"]["baseline"] is None


def test_benchmark_configuration_excludes_credentials(
    frozen_thread,
    benchmark,
):
    configuration = benchmark.benchmark_configuration(
        benchmark.get_settings(),
        frozen_thread,
        "conservative",
    )

    serialized = json.dumps(configuration)

    assert "api_key" not in serialized.lower()

    assert "sk_" not in serialized


def test_module_reloads_cleanly(benchmark):
    # A second load must not fail; guard against spec collisions.
    module = load_benchmark_module()

    assert callable(module.main)
