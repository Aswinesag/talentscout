"""Candidate analytical-model evaluation utility.

Evaluates a candidate Groq model (default ``qwen/qwen3.8-27b``) as a
replacement for the production analytical inference model
(``openai/gpt-oss-20b``) using the frozen real posting dataset of a
historical research thread. The production orchestration model
(``openai/gpt-oss-120b``) remains the synthesis model; only
relevance assessment and skill extraction use the candidate.

The utility reuses the existing production model factory, Pydantic
schemas, structured inference, relevance pipeline, skill extraction,
evidence verification and brief assembly. No production prompts,
schemas or policies are modified.

Stages (bounded subsets of the frozen dataset):

- ``compatibility``: three postings (one previously classified
  relevant, one irrelevant, one uncertain by the historical
  baseline) through bounded relevance inference.
- ``quality``: six representative postings through relevance
  inference plus skill extraction on confirmed relevant postings.
- ``benchmark``: the complete frozen dataset through the full
  verified brief pipeline.

Dry-run mode (default) validates the frozen dataset, selects the
deterministic subsets, plans batches, estimates token reservations
and prints the acceptance checklist with zero provider requests.
Live mode requires explicit ``--live`` authorization and executes
real Groq inference with the existing rate-limit safeguards. A
provider cooldown exceeding the configured waiting allowance stops
the evaluation immediately.

Results are written to an isolated evaluation directory
(``artifacts/evaluation/<model>/<stage>/``) so candidate results can
never be confused with production GPT-OSS artifacts. Historical
artifacts are never modified.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _load_benchmark_module():
    """Load the existing benchmark harness for reusable infrastructure."""

    path = ROOT / "scripts" / "benchmark_inference.py"

    spec = importlib.util.spec_from_file_location(
        "benchmark_inference",
        path,
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules.setdefault("benchmark_inference", module)

    spec.loader.exec_module(module)

    return module


benchmark = _load_benchmark_module()

from talent_scout.analytics.aggregation import (  # noqa: E402
    analyze_market,
    resolve_reference_time,
)
from talent_scout.analytics.intelligence import (  # noqa: E402
    build_market_intelligence,
)
from talent_scout.analytics.skill_extraction import extract_skills  # noqa: E402
from talent_scout.config import get_settings  # noqa: E402
from talent_scout.processing.cohorts import build_cohorts  # noqa: E402
from talent_scout.processing.inference_budget import (  # noqa: E402
    InferenceBudget,
)
from talent_scout.processing.inference_controller import (  # noqa: E402
    InferenceController,
)
from talent_scout.processing.inference_policy import InferenceTask  # noqa: E402
from talent_scout.processing.rate_limiter import InferenceWaitExceeded  # noqa: E402
from talent_scout.processing.relevance import (  # noqa: E402
    evaluate_relevance,
    verify_evidence,
)
from talent_scout.providers.llm import (  # noqa: E402
    create_llm,
    create_relevance_llm,
)
from talent_scout.reporting.assembler import generate_hiring_brief  # noqa: E402
from talent_scout.schemas.analytics import AnalyticsContext  # noqa: E402
from talent_scout.schemas.relevance import (  # noqa: E402
    PostingAssessmentBatch,
)
from talent_scout.schemas.search import SearchPlan  # noqa: E402

logger = logging.getLogger(__name__)

CANDIDATE_MODEL_DEFAULT = "qwen/qwen3.8-27b"

FROZEN_THREAD_DEFAULT = "e3dbd28b-036c-4e41-95ed-9d1ed64ffc99"

STAGES = ("compatibility", "quality", "benchmark")

# Deterministic subset sizes: the compatibility stage uses one
# previously relevant, one irrelevant and one uncertain posting;
# the quality stage uses two of each class. Selection takes the
# first members of each class in frozen artifact order.
CLASS_SAMPLE_COUNTS = {
    "compatibility": 1,
    "quality": 2,
}

VERDICT_CLASSES = ("relevant", "irrelevant", "uncertain")

CONSTRAINT_FIELDS = (
    "occupation",
    "geography",
    "seniority",
    "work_mode",
    "active_vacancy",
)

MAX_REJECTED_EVIDENCE_SAMPLES = 10


class RecordingLLM:
    """Provider-boundary recorder around the candidate model.

    Captures every structured-output invocation so evidence
    acceptance, identity consistency and token usage can be
    measured with the production validation functions. All other
    attribute access is delegated unchanged; the wrapped model
    remains the real production factory output.
    """

    def __init__(self, inner):
        self._inner = inner
        self.invocations = []

    def with_structured_output(self, schema, **kwargs):
        structured = self._inner.with_structured_output(schema, **kwargs)
        recorder = self

        class _RecordedStructured:
            def invoke(self, messages):
                result = structured.invoke(messages)
                recorder.invocations.append(
                    {
                        "schema": schema,
                        "result": result,
                        "messages": messages,
                    }
                )
                return result

        return _RecordedStructured()

    def __getattr__(self, name):
        return getattr(self._inner, name)


def load_reference_verdicts(thread_id: str) -> dict[str, str]:
    """Load the historical GPT-OSS verdicts as reference (not truth)."""

    path = Path("artifacts") / "retrieval" / thread_id / "relevance_decisions.json"

    records = json.loads(path.read_text(encoding="utf-8"))

    return {record["posting_id"]: record["verdict"] for record in records}


def select_subset(
    postings: list,
    reference: dict[str, str],
    stage: str,
) -> list:
    """Deterministically select the frozen stage subset.

    Benchmark uses the complete dataset. Compatibility and quality
    take the first members of each reference verdict class in
    frozen artifact order. The selection is a pure function of the
    frozen artifacts, so dry-run and live executions use identical
    inputs.
    """

    if stage == "benchmark":
        return list(postings)

    per_class = CLASS_SAMPLE_COUNTS[stage]

    by_class = {
        verdict: [
            posting
            for posting in postings
            if reference.get(posting.posting_id) == verdict
        ]
        for verdict in VERDICT_CLASSES
    }

    missing = [verdict for verdict, items in by_class.items() if len(items) < per_class]

    if missing:
        raise ValueError(
            f"Frozen dataset lacks reference postings for classes: {missing}"
        )

    subset = []

    for verdict in VERDICT_CLASSES:
        subset.extend(by_class[verdict][:per_class])

    return subset


def subset_plan(subset: list, plan: SearchPlan, settings) -> dict:
    """Plan relevance batches and estimate reservations offline."""

    controller = InferenceController(settings)

    planned = list(
        benchmark.build_inference_batches(
            subset,
            benchmark.relevance_message_builder(plan),
            controller,
            task=InferenceTask.RELEVANCE,
            max_items=settings.relevance_batch_size,
        )
    )

    return {
        "batch_count": len(planned),
        "batch_sizes": [len(batch.items) for batch in planned],
        "oversized_batches": sum(1 for batch in planned if batch.oversized),
        "estimated_reserved_tokens": sum(batch.estimated_tokens for batch in planned),
    }


def extract_batch_posting_ids(messages) -> list[str]:
    """Best-effort extraction of requested posting identities."""

    for message in reversed(messages):
        content = getattr(message, "content", None)

        if not isinstance(content, str):
            continue

        try:
            payload = json.loads(content)
        except (TypeError, ValueError):
            continue

        postings = payload.get("postings") if isinstance(payload, dict) else None

        if isinstance(postings, list):
            return [
                item.get("posting_id") for item in postings if isinstance(item, dict)
            ]

    return []


def summarize_invocations(
    invocations: list[dict],
    postings_by_id: dict,
) -> dict:
    """Measure parsing, identity, constraint coverage and evidence."""

    parsed_batches = 0
    schema_valid_batches = 0
    identity_mismatches = []
    constraint_assessments = 0
    missing_constraints = 0
    requirement_assessments = 0
    evidence_accepted = 0
    evidence_rejected = 0
    rejected_samples = []
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    usage_reported = 0
    provider_seconds = 0.0
    provider_time_reported = 0

    for invocation in invocations:
        result = invocation["result"]

        raw = None
        parsed = None

        if isinstance(result, dict):
            raw = result.get("raw")
            parsed = result.get("parsed")

            if result.get("parsing_error"):
                continue
        else:
            parsed = result

        if parsed is None:
            continue

        parsed_batches += 1

        if not isinstance(parsed, invocation["schema"]):
            continue

        schema_valid_batches += 1

        requested_ids = extract_batch_posting_ids(
            invocation["messages"],
        )

        if isinstance(parsed, PostingAssessmentBatch):
            returned_ids = [assessment.posting_id for assessment in parsed.assessments]
        else:
            returned_ids = [extraction.posting_id for extraction in parsed.extractions]

        if sorted(filter(None, requested_ids)) != sorted(returned_ids):
            identity_mismatches.append(
                {
                    "requested": requested_ids,
                    "returned": returned_ids,
                }
            )

        usage = getattr(raw, "usage_metadata", None)

        if usage:
            usage_reported += 1
            input_tokens += usage.get("input_tokens", 0) or 0
            output_tokens += usage.get("output_tokens", 0) or 0
            total_tokens += usage.get("total_tokens", 0) or 0

        metadata = getattr(raw, "response_metadata", None)

        timing = (metadata or {}).get("token_time") or (metadata or {}).get(
            "total_time"
        )

        if isinstance(timing, (int, float)):
            provider_time_reported += 1
            provider_seconds += timing

        # Measure evidence acceptance with the production
        # validator on the raw model assertions, before the
        # pipeline's own deterministic checks mutate them.
        # Skill batches have no constraint evidence to verify.
        if not isinstance(parsed, PostingAssessmentBatch):
            continue

        for assessment in parsed.assessments:
            posting = postings_by_id.get(assessment.posting_id)

            if posting is None:
                continue

            for field in CONSTRAINT_FIELDS:
                constraint = getattr(assessment, field)

                constraint_assessments += 1

                if constraint.status not in {"match", "mismatch"}:
                    continue

                verified = verify_evidence(
                    constraint.model_copy(),
                    posting,
                )

                if verified.status == constraint.status:
                    evidence_accepted += 1
                else:
                    evidence_rejected += 1

                    if len(rejected_samples) < (MAX_REJECTED_EVIDENCE_SAMPLES):
                        rejected_samples.append(
                            {
                                "posting_id": assessment.posting_id,
                                "constraint": field,
                                "evidence": constraint.evidence[:200],
                            }
                        )

            requirement_assessments += len(assessment.requirements)

            for requirement in assessment.requirements:
                if requirement.status not in {"match", "mismatch"}:
                    continue

                verified = verify_evidence(
                    requirement.model_copy(),
                    posting,
                )

                if verified.status == requirement.status:
                    evidence_accepted += 1
                else:
                    evidence_rejected += 1

    return {
        "structured_invocations": len(invocations),
        "parsed_batches": parsed_batches,
        "schema_valid_batches": schema_valid_batches,
        "identity_mismatch_count": len(identity_mismatches),
        "identity_mismatches": identity_mismatches[:10],
        "constraint_assessments": constraint_assessments,
        "missing_constraints": missing_constraints,
        "requirement_assessments": requirement_assessments,
        "evidence_accepted": evidence_accepted,
        "evidence_rejected": evidence_rejected,
        "rejected_evidence_samples": rejected_samples,
        "token_usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "responses_reported": usage_reported,
        },
        "provider_processing": {
            "seconds": round(provider_seconds, 3),
            "responses_reported": provider_time_reported,
        },
    }


def decision_summary(decisions) -> dict:
    """Classifications, completeness and reference disagreements."""

    verdicts = Counter(
        decision.verdict
        for decision in decisions
        if decision.execution_status == "completed"
    )

    completed = [
        decision for decision in decisions if decision.execution_status == "completed"
    ]

    failed = [
        decision.posting_id
        for decision in decisions
        if decision.execution_status == "failed"
    ]

    pending = [
        decision.posting_id
        for decision in decisions
        if decision.execution_status == "pending"
    ]

    return {
        "classifications": dict(verdicts),
        "completed": len(completed),
        "failed_ids": failed,
        "pending_ids": pending,
    }


def reference_disagreements(decisions, reference: dict[str, str]) -> list[dict]:
    """Document classification disagreements for manual review."""

    disagreements = []

    for decision in decisions:
        if decision.execution_status != "completed":
            continue

        reference_verdict = reference.get(decision.posting_id)

        if reference_verdict is None:
            continue

        if reference_verdict != decision.verdict:
            disagreements.append(
                {
                    "posting_id": decision.posting_id,
                    "reference_verdict": reference_verdict,
                    "evaluated_verdict": decision.verdict,
                    "reference_reason": None,
                    "evaluated_reason": decision.reason,
                }
            )

    return disagreements


def skill_summary(skill_assessments) -> dict:
    completed = sum(
        assessment.execution_status == "completed" for assessment in skill_assessments
    )

    return {
        "expected": len(skill_assessments),
        "completed": completed,
        "verified_skills": sum(
            len(assessment.skills) for assessment in skill_assessments
        ),
        "rejected_mentions": sum(
            assessment.rejected_mentions for assessment in skill_assessments
        ),
    }


def evaluation_directory(
    output_root: Path,
    model: str,
    stage: str,
    thread_id: str,
) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")

    slug = model.replace("/", "_")

    path = output_root / slug / stage / f"{thread_id}_{stamp}"

    if path.exists():
        raise FileExistsError(f"Evaluation directory already exists: {path}")

    path.mkdir(parents=True)

    return path


def acceptance_verdict(stage: str, metrics: dict) -> tuple[str, list[str]]:
    """Apply the stage acceptance criteria to measured metrics."""

    failures = []

    decisions = metrics["relevance"]

    if decisions["completed"] == 0 and not decisions["failed_ids"]:
        failures.append("No relevance assessments were evaluated.")

    if decisions["failed_ids"]:
        failures.append(f"Unresolved assessment failures: {decisions['failed_ids']}")

    if decisions["pending_ids"]:
        failures.append(f"Pending (unresolved) assessments: {decisions['pending_ids']}")

    inference = metrics["inference"]

    if inference["parsed_batches"] == 0:
        failures.append("No structured batch parsed successfully.")

    if inference["schema_valid_batches"] < inference["parsed_batches"]:
        failures.append("Structured batches failed schema validation.")

    if inference["identity_mismatch_count"]:
        failures.append("Posting identity inconsistencies were detected.")

    if stage in {"quality", "benchmark"}:
        skills = metrics["skills"]

        if skills["completed"] < skills["expected"]:
            failures.append("Skill extraction did not complete.")

    if stage == "benchmark":
        if not metrics["brief_verification"].get("verified"):
            failures.append("Hiring brief verification failed.")

        if metrics["execution_status"] != "complete":
            failures.append(
                "Execution status is "
                f"{metrics['execution_status']!r}, not complete; a "
                "verified deterministic fallback with incomplete "
                "analytics is not full model acceptance."
            )

    verdict = "PASSED" if not failures else "FAILED"

    return verdict, failures


def write_result(path: Path, payload: dict) -> None:
    benchmark.atomic_write_json(path, payload)


def print_summary(payload: dict, verdict: str, failures: list[str]) -> None:
    print("\nEvaluation summary:")
    print(f"  model           : {payload['model_id']}")
    print(f"  stage           : {payload['stage']}")
    print(f"  postings        : {payload['posting_count']}")
    print(
        "  relevance       : "
        f"{payload['relevance']['completed']} completed, "
        f"{len(payload['relevance']['failed_ids'])} failed, "
        f"{len(payload['relevance']['pending_ids'])} pending"
    )
    print(f"  classifications : {payload['relevance']['classifications']}")
    print(
        "  disagreements   : "
        f"{len(payload['reference_disagreements'])} vs frozen "
        "reference (recorded for manual review)"
    )
    print(
        "  evidence        : "
        f"{payload['inference']['evidence_accepted']} accepted, "
        f"{payload['inference']['evidence_rejected']} rejected"
    )
    print(
        "  tokens          : "
        f"{payload['inference']['token_usage']['total_tokens']} total "
        f"({payload['inference']['token_usage']['responses_reported']} "
        "responses reported)"
    )
    print(f"  rate-limit events: {payload['rate_limit_events']}")

    if payload.get("stopped_reason"):
        print(f"  stopped         : {payload['stopped_reason']}")

    if payload.get("failure"):
        print(f"  failure         : {payload['failure']}")

    print(f"\nACCEPTANCE: {verdict}")

    for failure in failures:
        print(f"  - {failure}")

    if payload.get("output_dir"):
        print(f"\nEvaluation artifacts written to: {payload['output_dir']}")


def run_optional_stages(
    stage: str,
    metrics: dict,
    workload: dict,
    decisions,
    postings_by_id: dict,
    candidate,
    candidate_settings,
    controller: InferenceController,
    plan_summary: dict,
    relevance_call_count: int,
):
    """Run skill extraction and benchmark analytics when relevant."""

    skill_assessments = []

    if stage in {"quality", "benchmark"}:
        confirmed = [
            postings_by_id[decision.posting_id]
            for decision in decisions
            if decision.execution_status == "completed"
            and decision.verdict == "relevant"
        ]

        skills_started = time.perf_counter()

        skill_assessments = extract_skills(
            postings=confirmed,
            llm=candidate,
            settings=candidate_settings,
            controller=controller,
            budget=InferenceBudget(
                max_calls=candidate_settings.skill_max_model_calls,
            ),
        )

        metrics["skills"] = skill_summary(skill_assessments)
        metrics["skills"]["stage_seconds"] = round(
            time.perf_counter() - skills_started,
            3,
        )

    if stage == "benchmark":
        run_benchmark_analytics(
            metrics,
            workload,
            decisions,
            skill_assessments,
            candidate_settings,
            controller,
            Path(metrics["output_dir"]),
        )
    else:
        # Bounded stages: relevance never exceeds its planned
        # batches; skill extraction is bounded by its own budget.
        planned_calls = plan_summary["batch_count"]
        if relevance_call_count > planned_calls:
            metrics["stopped_reason"] = (
                "Relevance request count exceeded the planned "
                f"batch count ({relevance_call_count} > {planned_calls})."
            )

    return skill_assessments


def run_stage(
    stage: str,
    model_id: str,
    thread_id: str,
    live: bool,
    output_root: Path,
) -> int:
    started = time.perf_counter()

    settings = get_settings()

    workload = benchmark.load_frozen_workload(thread_id)

    thread_id = workload["thread_id"]

    reference = load_reference_verdicts(thread_id)

    postings = workload["postings"]

    subset = select_subset(postings, reference, stage)

    postings_by_id = {posting.posting_id: posting for posting in subset}

    plan_summary = subset_plan(subset, workload["plan"], settings)

    output_dir = None
    stopped_reason = None
    decisions = []
    skill_assessments = []
    stopped_exit_code = None

    metrics = {
        "schema_version": 1,
        "utility": "evaluate_candidate_model",
        "model_id": model_id,
        "stage": stage,
        "mode": "live" if live else "dry_run",
        "thread_id": thread_id,
        "request": workload["request"],
        "posting_count": len(subset),
        "posting_ids": [posting.posting_id for posting in subset],
        "reference_verdicts": {
            posting.posting_id: reference.get(posting.posting_id) for posting in subset
        },
        "batch_plan": plan_summary,
        "relevance": {},
        "skills": {},
        "inference": {},
        "reference_disagreements": [],
        "brief_verification": {},
        "execution_status": None,
        "synthesis_fallback_used": None,
        "rate_limit_events": 0,
        "wall_clock_seconds": None,
        "stopped_reason": None,
        "failure": None,
        "output_dir": None,
        "acceptance": {"verdict": "NOT_EVALUATED", "failures": []},
    }

    try:
        if not live:
            return finish_dry_run(
                metrics,
                settings,
                started,
                output_root,
                model_id,
                stage,
            )

        output_dir = evaluation_directory(
            output_root,
            model_id,
            stage,
            thread_id,
        )

        metrics["output_dir"] = str(output_dir)

        # The candidate model replaces only the analytical model.
        # The orchestration model remains the production default.
        candidate_settings = settings.model_copy(
            update={
                "relevance_model": model_id,
                "enable_durable_recovery": False,
                "checkpoint_root": str(output_dir / "checkpoints"),
            },
        )

        candidate = RecordingLLM(
            create_relevance_llm(candidate_settings),
        )

        controller = InferenceController(candidate_settings)

        relevance_budget = InferenceBudget(
            max_calls=settings.relevance_max_model_calls,
        )

        relevance_started = time.perf_counter()

        decisions = evaluate_relevance(
            subset,
            workload["plan"],
            candidate,
            batch_size=settings.relevance_batch_size,
            max_batch_characters=settings.relevance_max_batch_characters,
            budget=relevance_budget,
            controller=controller,
        )

        relevance_elapsed = time.perf_counter() - relevance_started

        relevance_call_count = len(candidate.invocations)

        metrics["relevance"] = decision_summary(decisions)
        metrics["relevance"]["stage_seconds"] = round(
            relevance_elapsed,
            3,
        )

        metrics["reference_disagreements"] = reference_disagreements(
            decisions,
            reference,
        )

        # Production cooldown handling: a provider cooldown that
        # exceeds the waiting allowance does not raise out of the
        # pipeline; it halts the budget and leaves unresolved
        # assessments. Detection is based on the recorded
        # unresolved reasons, and downstream stages are skipped
        # immediately when relevance is incomplete.
        unresolved = [
            decision
            for decision in decisions
            if decision.execution_status != "completed"
        ]

        if unresolved:
            reasons = sorted(
                {decision.reason for decision in unresolved if decision.reason},
            )

            metrics["stopped_reason"] = (
                "Relevance assessment incomplete for "
                f"{len(unresolved)} of {len(subset)} postings: "
                + " | ".join(reasons[:3])
            )

            cooldown_stop = any(
                marker in reason.casefold()
                for reason in reasons
                for marker in (
                    "cooldown",
                    "wait allowance",
                    "wait budget",
                    "wait_budget",
                    "inferencewaitexceeded",
                )
            )

            stopped_exit_code = 2 if cooldown_stop else 1

            metrics["inference"] = summarize_invocations(
                candidate.invocations,
                postings_by_id,
            )

            metrics["inference"]["request_count"] = len(candidate.invocations)

            metrics["rate_limit_events"] = int(
                getattr(controller, "rate_limit_events", 0)
            )

            logger.warning("Evaluation stopped: %s", metrics["stopped_reason"])

        skill_assessments = []

        if not unresolved:
            skill_assessments = run_optional_stages(
                stage,
                metrics,
                workload,
                decisions,
                postings_by_id,
                candidate,
                candidate_settings,
                controller,
                plan_summary,
                relevance_call_count,
            )

            metrics["inference"] = summarize_invocations(
                candidate.invocations,
                postings_by_id,
            )

            metrics["inference"]["request_count"] = len(
                candidate.invocations,
            )

            metrics["rate_limit_events"] = int(
                getattr(controller, "rate_limit_events", 0)
            )

    except InferenceWaitExceeded as error:
        stopped_reason = (
            f"Provider cooldown exceeded the configured waiting allowance: {error}"
        )

        metrics["stopped_reason"] = stopped_reason

        if "candidate" in locals():
            metrics["inference"] = summarize_invocations(
                candidate.invocations,
                postings_by_id,
            )

        metrics["relevance"] = decision_summary(decisions)

        if skill_assessments:
            metrics["skills"] = skill_summary(skill_assessments)

        logger.warning("Evaluation stopped: %s", stopped_reason)

    except Exception as error:  # noqa: BLE001 - partial-result capture
        metrics["failure"] = (f"{type(error).__name__}: {error}")[:300]

        metrics["inference"] = summarize_invocations(
            candidate.invocations if "candidate" in locals() else [],
            postings_by_id,
        )

        metrics["relevance"] = decision_summary(decisions)

        if skill_assessments:
            metrics["skills"] = skill_summary(skill_assessments)

        logger.exception("Evaluation failed: %s", metrics["failure"])

    metrics["wall_clock_seconds"] = round(
        time.perf_counter() - started,
        3,
    )

    verdict, failures = acceptance_verdict(stage, metrics)

    metrics["acceptance"] = {
        "verdict": verdict,
        "failures": failures,
    }

    if output_dir is not None:
        write_result(output_dir / "evaluation_result.json", metrics)

        persist_stage_artifacts(output_dir, decisions, skill_assessments)

    print_summary(metrics, verdict, failures)

    if metrics.get("stopped_reason"):
        return stopped_exit_code if stopped_exit_code is not None else 2

    return 0 if verdict == "PASSED" else 1


def finish_dry_run(
    metrics: dict,
    settings,
    started: float,
    output_root: Path,
    model_id: str,
    stage: str,
) -> int:
    """Validate inputs and print the plan without provider calls."""

    metrics["wall_clock_seconds"] = round(
        time.perf_counter() - started,
        3,
    )

    metrics["acceptance"] = {
        "verdict": "NOT_EVALUATED",
        "failures": [],
        "note": (
            "Dry-run validation only; no provider inference was "
            "performed and no acceptance decision was made."
        ),
    }

    policy = settings.relevance_max_wait_seconds

    print("Frozen dataset validated:")
    print(f"  thread_id   : {metrics['thread_id']}")
    print(f"  request     : {metrics['request']}")
    print(f"  stage       : {stage}")
    print(f"  model       : {model_id}")
    print(f"  postings    : {metrics['posting_count']}")
    print(f"  posting IDs : {metrics['posting_ids']}")
    print(f"  reference   : {metrics['reference_verdicts']}")
    print("\nPlanned relevance batches (no provider requests):")
    print(f"  batch count : {metrics['batch_plan']['batch_count']}")
    print(f"  batch sizes : {metrics['batch_plan']['batch_sizes']}")
    print(f"  oversized   : {metrics['batch_plan']['oversized_batches']}")
    print(
        "  estimated reserved tokens: "
        f"{metrics['batch_plan']['estimated_reserved_tokens']}"
    )
    print(f"\nRelevance waiting allowance: {policy}s")

    if stage in {"quality", "benchmark"}:
        print(
            "Skill extraction: planned on confirmed relevant "
            "postings after relevance assessment."
        )

    if stage == "benchmark":
        print(
            "Synthesis: production orchestration model "
            f"({settings.groq_model}) with verified brief export."
        )

    print("\nProvider requests issued: 0 (dry-run)")
    print("Acceptance: NOT_EVALUATED — run with --live to execute the evaluation.")

    return 0


def run_benchmark_analytics(
    metrics: dict,
    workload: dict,
    decisions,
    skill_assessments,
    candidate_settings,
    controller: InferenceController,
    output_dir: Path,
) -> None:
    """Deterministic analytics plus verified brief for the benchmark."""

    postings = workload["postings"]

    statistics = workload["retrieval_statistics"]

    completed = sum(decision.execution_status == "completed" for decision in decisions)

    cohorts = build_cohorts(postings, decisions)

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

    has_constraints = bool(workload["plan"].work_mode or workload["plan"].details)

    intelligence = build_market_intelligence(
        market=market,
        assessments=skill_assessments,
        minimum_postings=workload["plan"].minimum_postings,
        has_mandatory_constraints=has_constraints,
        inference_statistics=dict(
            controller.stage_statistics(InferenceTask.SKILLS),
        ),
    )

    state = {
        "raw_request": workload["request"],
        "market_intelligence": intelligence.model_dump(mode="json"),
        "retrieval_statistics": statistics,
        "search_plan": workload["plan"].model_dump(mode="json"),
        "search_attempts": [],
        "clarification_history": [],
    }

    # The orchestration model remains the production default; the
    # candidate replaces analytical inference only.
    orchestration_llm = create_llm(get_settings())

    brief_result = generate_hiring_brief(
        state,
        workload["thread_id"],
        llm=orchestration_llm,
        controller=controller,
    )

    metrics["brief_verification"] = brief_result.get(
        "brief_verification",
        {},
    )

    metrics["execution_status"] = brief_result.get("execution_status")

    metrics["synthesis_fallback_used"] = bool(
        brief_result.get("synthesis_statistics", {}).get("fallback_used")
    )

    benchmark.atomic_write_json(
        output_dir / "hiring_brief.json",
        brief_result.get("hiring_brief", {}),
    )

    benchmark.atomic_write_json(
        output_dir / "market_intelligence.json",
        intelligence.model_dump(mode="json"),
    )


def persist_stage_artifacts(
    output_dir: Path,
    decisions,
    skill_assessments,
) -> None:
    """Persist decisions and skill assessments when they exist."""

    if decisions:
        benchmark.atomic_write_json(
            output_dir / "relevance_decisions.json",
            [decision.model_dump(mode="json") for decision in decisions],
        )

    if skill_assessments:
        benchmark.atomic_write_json(
            output_dir / "skill_assessments.json",
            [assessment.model_dump(mode="json") for assessment in skill_assessments],
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a candidate analytical model against the "
            "frozen real posting dataset. Dry-run by default; "
            "explicit --live authorization is required for "
            "provider inference."
        ),
    )

    parser.add_argument(
        "--model",
        default=CANDIDATE_MODEL_DEFAULT,
        help=(f"Candidate model identifier (default: {CANDIDATE_MODEL_DEFAULT})."),
    )

    parser.add_argument(
        "--thread-id",
        default=FROZEN_THREAD_DEFAULT,
        help=(
            "Canonical UUID of the frozen historical thread "
            f"(default: {FROZEN_THREAD_DEFAULT})."
        ),
    )

    parser.add_argument(
        "--stage",
        choices=STAGES,
        required=True,
        help="Evaluation stage: compatibility, quality or benchmark.",
    )

    parser.add_argument(
        "--live",
        action="store_true",
        help="Explicitly authorize live provider inference (Groq).",
    )

    parser.add_argument(
        "--output-root",
        default="artifacts/evaluation",
        help="Isolated root for evaluation artifacts.",
    )

    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)

    return run_stage(
        stage=args.stage,
        model_id=args.model,
        thread_id=args.thread_id,
        live=args.live,
        output_root=Path(args.output_root),
    )


if __name__ == "__main__":
    raise SystemExit(main())
