"""Controlled inference benchmark on a frozen real-posting workload.

Replays the previously retrieved postings of a historical thread
through real relevance inference, skill extraction and verified
synthesis without issuing new Adzuna requests.

Dry-run mode (default) validates the frozen dataset, plans
batches, estimates token reservations and prints the selected
inference policies with zero provider requests. Live mode
requires explicit ``--live`` authorization and executes real
Groq inference.

The historical baseline includes retrieval time; the frozen
replay does not. The closest comparable timing interval is
relevance-start to synthesis-end.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from talent_scout.analytics.aggregation import (
    analyze_market,
    resolve_reference_time,
)
from talent_scout.analytics.intelligence import build_market_intelligence
from talent_scout.analytics.skill_extraction import extract_skills
from talent_scout.config import Settings, get_settings
from talent_scout.processing.cohorts import build_cohorts
from talent_scout.processing.inference_batches import build_inference_batches
from talent_scout.processing.inference_budget import InferenceBudget as Budget
from talent_scout.processing.inference_controller import InferenceController
from talent_scout.processing.inference_policy import InferenceTask, get_policy
from talent_scout.processing.recovery import canonical_thread_id
from talent_scout.providers.llm import create_relevance_llm
from talent_scout.reporting.assembler import generate_hiring_brief
from talent_scout.schemas.analytics import AnalyticsContext
from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.retrieval import RetrievalStatistics
from talent_scout.schemas.search import SearchPlan

logger = logging.getLogger(__name__)

BASELINE_METRIC_KEYS = (
    "estimated_tokens_reserved",
    "actual_tokens_reported",
    "total_wait_seconds",
    "requests_admitted",
    "successful_requests",
    "failed_requests",
    "rate_limit_events",
    "logical_invocations",
    "batch_count",
)


def load_frozen_workload(thread_id: str) -> dict:
    """Load and validate the frozen retrieval artifacts."""

    canonical = canonical_thread_id(thread_id)

    artifact_dir = Path("artifacts") / "retrieval" / canonical

    required = {
        "raw_postings.json",
        "search_plan.json",
        "run_notes.json",
        "retrieval_statistics.json",
        "relevance_inference_statistics.json",
    }

    missing = [name for name in required if not (artifact_dir / name).exists()]

    if missing:
        raise FileNotFoundError(
            f"Frozen retrieval artifacts missing for thread {canonical}: {missing}"
        )

    def load(name: str) -> dict | list:
        return json.loads((artifact_dir / name).read_text(encoding="utf-8"))

    postings_raw = load("raw_postings.json")

    if not isinstance(postings_raw, list) or not postings_raw:
        raise ValueError("Frozen dataset contains no postings.")

    postings = [JobPosting.model_validate(record) for record in postings_raw]

    identifiers = [posting.posting_id for posting in postings]

    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Frozen dataset contains duplicate posting identifiers.")

    plan = SearchPlan.model_validate(load("search_plan.json"))

    notes = load("run_notes.json")

    retrieval_statistics = RetrievalStatistics.model_validate(
        load("retrieval_statistics.json")
    )

    baseline_relevance = load("relevance_inference_statistics.json")

    if retrieval_statistics.unique_postings != len(postings):
        raise ValueError("Retrieval statistics do not match the frozen dataset.")

    return {
        "thread_id": canonical,
        "request": notes.get("request", ""),
        "postings": postings,
        "plan": plan,
        "retrieval_statistics": retrieval_statistics.model_dump(mode="json"),
        "baseline_relevance": baseline_relevance,
        "artifact_dir": artifact_dir,
    }


def benchmark_directory(thread_id: str) -> Path:
    """Create an isolated benchmark artifact directory."""

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")

    benchmark_id = f"{thread_id}_{stamp}"

    path = Path("artifacts") / "benchmarks" / benchmark_id

    if path.exists():
        raise FileExistsError(f"Benchmark directory already exists: {path}")

    path.mkdir(parents=True)

    return path


def atomic_write_json(path: Path, payload: dict) -> None:
    from talent_scout.processing.persistence import atomic_write_json as write

    write(path, payload)


def benchmark_configuration(
    settings: Settings,
    thread_id: str,
    reconciliation_mode: str,
) -> dict:
    """Configuration snapshot without credentials."""

    return {
        "benchmark_version": 1,
        "thread_id": thread_id,
        "reconciliation_mode": reconciliation_mode,
        "reconciliation_margin": settings.inference_reconciliation_margin,
        "min_charge_ratio": settings.inference_min_charge_ratio,
        "relevance_model": settings.relevance_model,
        "relevance_batch_size": settings.relevance_batch_size,
        "relevance_max_batch_characters": settings.relevance_max_batch_characters,
        "relevance_max_model_calls": settings.relevance_max_model_calls,
        "skill_batch_size": settings.skill_batch_size,
        "skill_max_model_calls": settings.skill_max_model_calls,
        "relevance_tokens_per_minute": settings.relevance_tokens_per_minute,
        "relevance_requests_per_minute": settings.relevance_requests_per_minute,
        "policies": {
            str(task): {
                "schema_tokens": get_policy(task, settings).schema_tokens,
                "base_output_tokens": get_policy(
                    task,
                    settings,
                ).base_output_tokens,
                "output_tokens_per_posting": get_policy(
                    task,
                    settings,
                ).output_tokens_per_posting,
                "max_output_tokens": get_policy(task, settings).max_output_tokens,
                "max_batch_items": get_policy(task, settings).max_batch_items,
            }
            for task in InferenceTask
        },
    }


def plan_batches(workload: dict, settings: Settings) -> dict:
    """Plan batches without any provider admission."""

    controller = InferenceController(settings)

    planned = list(
        build_inference_batches(
            workload["postings"],
            relevance_message_builder(workload["plan"]),
            controller,
            task=InferenceTask.RELEVANCE,
            max_items=settings.relevance_batch_size,
        )
    )

    estimated_total = sum(batch.estimated_tokens for batch in planned)

    return {
        "relevance_batches": [len(batch.items) for batch in planned],
        "relevance_batch_count": len(planned),
        "relevance_oversized_batches": sum(1 for batch in planned if batch.oversized),
        "relevance_estimated_reserved_tokens": estimated_total,
        "frozen_postings": len(workload["postings"]),
    }


def relevance_message_builder(plan: SearchPlan):
    from talent_scout.processing.relevance import build_relevance_messages

    def builder(batch: list[JobPosting]):
        return build_relevance_messages(batch, plan)

    return builder


def run_dry_run(workload: dict, settings: Settings, mode: str) -> int:
    plan_summary = plan_batches(workload, settings)

    print("Frozen dataset validated:")
    print(f"  thread_id      : {workload['thread_id']}")
    print(f"  request        : {workload['request']}")
    print(f"  postings       : {plan_summary['frozen_postings']}")
    print(
        f"  search plan    : {workload['plan'].primary_title} / "
        f"{workload['plan'].location} ({workload['plan'].country_code})"
    )

    print("\nPlanned relevance batches (no provider requests):")
    print(f"  batch count    : {plan_summary['relevance_batch_count']}")
    print(f"  batch sizes    : {plan_summary['relevance_batches']}")
    print(f"  oversized      : {plan_summary['relevance_oversized_batches']}")
    print(
        "  estimated reserved tokens: "
        f"{plan_summary['relevance_estimated_reserved_tokens']}"
    )

    print("\nSelected inference policies:")
    for task in InferenceTask:
        policy = get_policy(task, settings)
        print(
            f"  {task.value:10s} schema={policy.schema_tokens} "
            f"base_output={policy.base_output_tokens} "
            f"per_posting={policy.output_tokens_per_posting} "
            f"max_output={policy.max_output_tokens} "
            f"max_batch_items={policy.max_batch_items}"
        )

    print(f"\nReconciliation mode: {mode}")
    print("Provider requests issued: 0 (dry-run)")

    return 0


def run_live_benchmark(
    workload: dict,
    settings: Settings,
    mode: str,
    bench_dir: Path,
) -> int:
    started = time.perf_counter()

    thread_id = workload["thread_id"]

    llm = create_relevance_llm(settings)

    controller = InferenceController(settings)

    relevance_budget = Budget(max_calls=settings.relevance_max_model_calls)

    # ------------------------------------------------------
    # Relevance inference (real provider calls)
    # ------------------------------------------------------

    relevance_started = time.perf_counter()

    decisions = evaluate_relevance_frozen(
        workload,
        settings,
        llm,
        controller,
        relevance_budget,
    )

    relevance_elapsed = time.perf_counter() - relevance_started

    postings = workload["postings"]

    cohorts = build_cohorts(postings, decisions)

    # ------------------------------------------------------
    # Market analytics (deterministic)
    # ------------------------------------------------------

    statistics = workload["retrieval_statistics"]

    completed = sum(decision.execution_status == "completed" for decision in decisions)

    context = AnalyticsContext(
        role=workload["plan"].primary_title,
        location=workload["plan"].location,
        country_code=workload["plan"].country_code,
        requested_currency=workload["plan"].currency,
        lookback_days=workload["plan"].lookback_days,
        reference_time=resolve_reference_time(postings),
        coverage=statistics["coverage"],
        retained_postings=len(postings),
        completed_assessments=completed,
        failed_assessments=sum(
            decision.execution_status == "failed" for decision in decisions
        ),
        pending_assessments=sum(
            decision.execution_status == "pending" for decision in decisions
        ),
        retrieval_warnings=[],
    )

    market = analyze_market(
        exact_postings=cohorts.exact,
        occupational_postings=cohorts.occupational,
        context=context,
    )

    # ------------------------------------------------------
    # Skill extraction (real provider calls)
    # ------------------------------------------------------

    skills_started = time.perf_counter()

    skill_budget = Budget(max_calls=settings.skill_max_model_calls)

    skill_assessments = extract_skills(
        postings=cohorts.occupational,
        llm=llm,
        settings=settings,
        controller=controller,
        budget=skill_budget,
    )

    skills_elapsed = time.perf_counter() - skills_started

    has_constraints = bool(workload["plan"].work_mode or workload["plan"].details)

    intelligence = build_market_intelligence(
        market=market,
        assessments=skill_assessments,
        minimum_postings=workload["plan"].minimum_postings,
        has_mandatory_constraints=has_constraints,
        inference_statistics=dict(controller.stage_statistics(InferenceTask.SKILLS)),
    )

    # ------------------------------------------------------
    # Verified synthesis (real provider call)
    # ------------------------------------------------------

    synthesis_started = time.perf_counter()

    state = {
        "raw_request": workload["request"],
        "market_intelligence": intelligence.model_dump(mode="json"),
        "retrieval_statistics": statistics,
        "search_plan": workload["plan"].model_dump(mode="json"),
        "search_attempts": [],
        "clarification_history": [],
    }

    brief_result = generate_hiring_brief(
        state,
        thread_id,
        llm=llm,
        controller=controller,
    )

    synthesis_elapsed = time.perf_counter() - synthesis_started

    total_elapsed = time.perf_counter() - started

    # ------------------------------------------------------
    # Export benchmark artifacts
    # ------------------------------------------------------

    return export_benchmark_artifacts(
        bench_dir=bench_dir,
        workload=workload,
        settings=settings,
        mode=mode,
        controller=controller,
        decisions=decisions,
        skill_assessments=skill_assessments,
        intelligence=intelligence,
        brief_result=brief_result,
        timings={
            "relevance_stage_seconds": round(relevance_elapsed, 3),
            "skills_stage_seconds": round(skills_elapsed, 3),
            "synthesis_stage_seconds": round(synthesis_elapsed, 3),
            "total_inference_seconds": round(total_elapsed, 3),
        },
    )


def evaluate_relevance_frozen(
    workload: dict,
    settings: Settings,
    llm,
    controller: InferenceController,
    budget,
):
    from talent_scout.processing.relevance import evaluate_relevance

    return evaluate_relevance(
        workload["postings"],
        workload["plan"],
        llm,
        batch_size=settings.relevance_batch_size,
        max_batch_characters=settings.relevance_max_batch_characters,
        budget=budget,
        controller=controller,
    )


def build_comparison(
    baseline: dict,
    measured_relevance: dict,
) -> dict:
    """Build the baseline-versus-measured comparison table."""

    return {
        "disclosure": (
            "The historical baseline includes retrieval and total pipeline "
            "time; the frozen replay does not. The closest comparable "
            "timing interval is relevance-start to synthesis-end."
        ),
        "relevance_reserved_tokens": {
            "baseline": baseline.get("estimated_tokens_reserved"),
            "measured": measured_relevance.get("reserved_tokens"),
        },
        "relevance_actual_tokens": {
            "baseline": baseline.get("actual_tokens_reported"),
            "measured": measured_relevance.get("actual_tokens_reported"),
        },
        "relevance_admission_waiting_seconds": {
            "baseline": baseline.get("total_wait_seconds"),
            "measured": measured_relevance.get("admission_waiting_seconds"),
        },
        "relevance_invocations": {
            "baseline": baseline.get("logical_invocations"),
            "measured": measured_relevance.get("logical_invocations"),
        },
    }


def export_benchmark_artifacts(
    *,
    bench_dir: Path,
    workload: dict,
    settings: Settings,
    mode: str,
    controller: InferenceController,
    decisions,
    skill_assessments,
    intelligence,
    brief_result,
    timings: dict,
) -> int:
    baseline_relevance = workload["baseline_relevance"]

    measured_stages = {
        "relevance": controller.stage_statistics(InferenceTask.RELEVANCE),
        "skills": controller.stage_statistics(InferenceTask.SKILLS),
        "synthesis": controller.stage_statistics(InferenceTask.SYNTHESIS),
    }

    baseline_metrics = {
        "disclosure": (
            "The historical baseline includes retrieval and total pipeline "
            "time; the frozen replay does not. The closest comparable "
            "timing interval is relevance-start to synthesis-end."
        ),
        "thread_id": workload["thread_id"],
        "relevance": {key: baseline_relevance.get(key) for key in BASELINE_METRIC_KEYS},
    }

    measured_metrics = {
        "disclosure": baseline_metrics["disclosure"],
        "reconciliation_mode": mode,
        "stage_timings": timings,
        "relevance": measured_stages["relevance"],
        "skills": measured_stages["skills"],
        "synthesis": measured_stages["synthesis"],
        "global": controller.statistics(),
        "assessment_completeness": {
            "relevance_completed": sum(
                decision.execution_status == "completed" for decision in decisions
            ),
            "relevance_expected": len(workload["postings"]),
            "skill_completed": sum(
                assessment.execution_status == "completed"
                for assessment in skill_assessments
            ),
            "skill_expected": len(skill_assessments),
        },
        "brief_verification": brief_result.get("brief_verification", {}),
        "fallback_used": bool(
            brief_result.get("synthesis_statistics", {}).get("fallback_used")
        ),
    }

    baseline = baseline_metrics["relevance"]
    measured_relevance = measured_stages["relevance"]

    comparison = build_comparison(baseline, measured_relevance)

    # Execution completeness is reported independently of
    # output verification. A verified brief with incomplete
    # assessment coverage is a limited execution, not a
    # complete one; deterministic fallback alone does not
    # make execution incomplete.
    relevance_complete = len(decisions) == len(workload["postings"]) and all(
        decision.execution_status == "completed" for decision in decisions
    )

    skills_complete = all(
        assessment.execution_status == "completed" for assessment in skill_assessments
    )

    provider_degradation = getattr(controller, "rate_limit_events", 0) > 0

    if relevance_complete and skills_complete and not provider_degradation:
        execution_status = "complete"
    else:
        execution_status = "limited"

    measured_metrics["execution_status"] = execution_status
    measured_metrics["provider_degradation"] = provider_degradation

    atomic_write_json(
        bench_dir / "benchmark_configuration.json",
        benchmark_configuration(settings, workload["thread_id"], mode),
    )

    atomic_write_json(
        bench_dir / "dataset_manifest.json",
        {
            "thread_id": workload["thread_id"],
            "request": workload["request"],
            "posting_count": len(workload["postings"]),
            "posting_ids": [p.posting_id for p in workload["postings"]],
            "search_plan": workload["plan"].model_dump(mode="json"),
            "retrieval_statistics": workload["retrieval_statistics"],
        },
    )

    atomic_write_json(bench_dir / "baseline_metrics.json", baseline_metrics)

    atomic_write_json(bench_dir / "measured_metrics.json", measured_metrics)

    atomic_write_json(bench_dir / "comparison.json", comparison)

    atomic_write_json(
        bench_dir / "relevance_decisions.json",
        [decision.model_dump(mode="json") for decision in decisions],
    )

    atomic_write_json(
        bench_dir / "skill_assessments.json",
        [assessment.model_dump(mode="json") for assessment in skill_assessments],
    )

    atomic_write_json(
        bench_dir / "market_intelligence.json",
        intelligence.model_dump(mode="json"),
    )

    brief = brief_result.get("hiring_brief")

    brief_dict = brief if isinstance(brief, dict) else {}

    atomic_write_json(bench_dir / "hiring_brief.json", brief_dict)

    narrative = brief_dict.get("narrative", "")

    (bench_dir / "hiring_brief.md").write_text(
        narrative if isinstance(narrative, str) else json.dumps(narrative, indent=2),
        encoding="utf-8",
    )

    atomic_write_json(
        bench_dir / "verification_report.json",
        {
            "brief_verification": measured_metrics["brief_verification"],
            "fallback_used": measured_metrics["fallback_used"],
        },
    )

    verified = bool(measured_metrics["brief_verification"].get("verified", False))

    report_lines = [
        "# Inference benchmark report",
        "",
        f"- Thread: {workload['thread_id']}",
        f"- Reconciliation mode: {mode}",
        f"- Frozen postings: {len(workload['postings'])}",
        f"- Relevance stage: {timings['relevance_stage_seconds']}s",
        f"- Skills stage: {timings['skills_stage_seconds']}s",
        f"- Synthesis stage: {timings['synthesis_stage_seconds']}s",
        f"- Total inference wall clock: {timings['total_inference_seconds']}s",
        f"- Brief verified: {verified}",
        f"- Execution status: {execution_status}",
        f"- Provider degradation: {provider_degradation}",
        f"- Fallback used: {measured_metrics['fallback_used']}",
        "",
        "## Disclosure",
        "",
        baseline_metrics["disclosure"],
        "",
        "## Relevance comparison",
        "",
        "| Metric | Baseline | Measured |",
        "|---|---:|---:|",
        (
            "| Reserved tokens | "
            f"{comparison['relevance_reserved_tokens']['baseline']} | "
            f"{comparison['relevance_reserved_tokens']['measured']} |"
        ),
        (
            f"| Actual tokens | {comparison['relevance_actual_tokens']['baseline']} "
            f"| {comparison['relevance_actual_tokens']['measured']} |"
        ),
        (
            f"| Admission waiting (s) | "
            f"{comparison['relevance_admission_waiting_seconds']['baseline']} "
            f"| {comparison['relevance_admission_waiting_seconds']['measured']} |"
        ),
    ]

    if execution_status == "limited":
        report_lines.extend(
            [
                "",
                "## Limitations",
                "",
                "This benchmark did not achieve complete assessment "
                "coverage or experienced provider degradation; it "
                "must not be interpreted as unconditional functional "
                "acceptance. Partial artifacts are preserved.",
            ]
        )

    (bench_dir / "benchmark_report.md").write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print(f"\nBenchmark artifacts written to: {bench_dir}")

    if not verified:
        print(
            "VERDICT: FAILED — hiring brief verification did not pass; "
            "failed verification prevents a successful benchmark verdict.",
        )

        return 1

    if execution_status == "limited":
        print(
            "VERDICT: LIMITED — brief verified, but execution is "
            f"incomplete (relevance_complete={relevance_complete}, "
            f"skills_complete={skills_complete}, "
            f"provider_degradation={provider_degradation}). "
            "This is not unconditional functional acceptance."
        )

        return 0

    print(
        "VERDICT: PASSED — EXECUTION COMPLETE — brief verified, "
        f"fallback used: {measured_metrics['fallback_used']}"
    )

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Controlled inference benchmark replaying a frozen real "
            "posting dataset without new Adzuna requests."
        ),
    )

    parser.add_argument(
        "--thread-id",
        required=True,
        help="Canonical UUID of the historical retrieval thread to replay.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Validate the frozen dataset, plan batches, estimate "
            "reservations and print policies with zero provider "
            "requests (default when --live is absent)."
        ),
    )

    parser.add_argument(
        "--live",
        action="store_true",
        help="Explicitly authorize live provider inference (Groq).",
    )

    parser.add_argument(
        "--reconciliation-mode",
        choices=["conservative", "buffered_actual"],
        default=None,
        help="Override the token reconciliation mode for this benchmark.",
    )

    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)

    settings = get_settings()

    workload = load_frozen_workload(args.thread_id)

    # Canonical UUID validation happens before any filesystem
    # path is derived from the supplied identifier, preventing
    # path traversal through CLI arguments.
    canonical_thread = workload["thread_id"]

    mode = args.reconciliation_mode or settings.inference_reconciliation_mode

    if not args.live:
        settings = settings.model_copy(
            update={"inference_reconciliation_mode": mode},
        )

        return run_dry_run(workload, settings, mode)

    bench_dir = benchmark_directory(canonical_thread)

    # The benchmark must not restore previous model-generated
    # assessments and must not touch production checkpoint paths.
    settings = settings.model_copy(
        update={
            "inference_reconciliation_mode": mode,
            "enable_durable_recovery": False,
            "checkpoint_root": str(bench_dir / "checkpoints"),
        },
    )

    return run_live_benchmark(workload, settings, mode, bench_dir)


if __name__ == "__main__":
    sys.exit(main())
