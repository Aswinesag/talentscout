"""Single-posting skill-identity diagnostic probe (Stage 2 audit).

Offline diagnostic for the Qwen Stage 2 quality failure, in which
the candidate model returned schema-valid ``SkillExtractionBatch``
payloads with an empty extractions list for posting
``adzuna:gb:6002359355``. The raw model responses were not persisted
during that run, so the exact model output cannot be reconstructed;
this probe captures sanitized structured-response identity
information (schema validity, extraction counts, returned posting
identifiers) for one frozen posting under the production inference
pipeline.

Dry-run by default: validates the posting against the frozen dataset
and prints the probe plan without provider calls. Explicit ``--live``
authorization is required for provider inference. Results are
persisted to an isolated diagnostics directory; frozen artifacts are
never modified and no raw model text or posting content is saved.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

from talent_scout.analytics.skill_extraction import extract_skills
from talent_scout.config import get_settings
from talent_scout.processing.inference_budget import InferenceBudget
from talent_scout.processing.inference_controller import InferenceController
from talent_scout.schemas.posting import JobPosting

CANDIDATE_MODEL_DEFAULT = "qwen/qwen3.8-27b"
FROZEN_THREAD_DEFAULT = "e3dbd28b-036c-4e41-95ed-9d1ed64ffc99"
FAILED_POSTING_DEFAULT = "adzuna:gb:6002359355"


def load_evaluation_module():
    """Load the evaluation utility for its RecordingLLM wrapper."""

    script = Path(__file__).resolve().parent / "evaluate_candidate_model.py"

    spec = importlib.util.spec_from_file_location(
        "evaluate_candidate_model",
        script,
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules.setdefault("evaluate_candidate_model", module)

    spec.loader.exec_module(module)

    return module


def load_frozen_posting(thread_id: str, posting_id: str) -> JobPosting:
    path = Path("artifacts") / "retrieval" / thread_id / "raw_postings.json"

    postings = json.loads(path.read_text(encoding="utf-8"))

    for posting in postings:
        if posting["posting_id"] == posting_id:
            return JobPosting.model_validate(posting)

    available = ", ".join(item["posting_id"] for item in postings)

    raise ValueError(
        f"Posting {posting_id!r} is not in the frozen dataset "
        f"for thread {thread_id}. Available: {available}",
    )


def probe_directory(output_root: Path, model_id: str) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")

    slug = model_id.replace("/", "_")

    path = output_root / slug / f"single_posting_{stamp}"

    if path.exists():
        raise FileExistsError(f"Probe directory already exists: {path}")

    path.mkdir(parents=True)

    return path


def identity_summary(invocations: list[dict]) -> list[dict]:
    """Sanitized per-invocation identity information only."""

    summaries = []

    for invocation in invocations:
        result = invocation["result"]

        parsed = result.get("parsed") if isinstance(result, dict) else result

        schema_name = getattr(
            invocation["schema"],
            "__name__",
            str(invocation["schema"]),
        )

        entry = {
            "schema": schema_name,
            "parsed": parsed is not None,
            "schema_valid": isinstance(parsed, invocation["schema"]),
        }

        if isinstance(parsed, invocation["schema"]) and hasattr(parsed, "extractions"):
            entry["extraction_count"] = len(parsed.extractions)

            entry["returned_posting_ids"] = [
                extraction.posting_id for extraction in parsed.extractions
            ]

            entry["skill_counts"] = {
                extraction.posting_id: len(extraction.skills)
                for extraction in parsed.extractions
            }

        summaries.append(entry)

    return summaries


def run_probe(
    model_id: str,
    thread_id: str,
    posting_id: str,
    live: bool,
    output_root: Path,
) -> int:
    started = datetime.now(UTC)

    posting = load_frozen_posting(thread_id, posting_id)

    evaluation = load_evaluation_module()

    report = {
        "probe": "single_posting_skill_identity",
        "model_id": model_id,
        "thread_id": thread_id,
        "posting_id": posting_id,
        "posting_title": posting.title,
        "mode": "live" if live else "dry_run",
        "started": started.isoformat(),
        "invocations": [],
        "assessments": [],
    }

    if not live:
        report["plan"] = {
            "note": (
                "Dry-run. Live execution would run the production "
                "extract_skills pipeline for exactly one frozen "
                "posting and record sanitized structured-response "
                "identity information."
            ),
        }

        destination = probe_directory(output_root, model_id)

        (destination / "probe_result.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print("Single-posting skill-identity probe (dry-run)")
        print(f"  model      : {model_id}")
        print(f"  thread     : {thread_id}")
        print(f"  posting    : {posting_id} ({posting.title})")
        print(f"  artifacts  : {destination}")
        print("PROBE READY — re-run with --live to execute.")

        return 0

    settings = get_settings()

    candidate_settings = settings.model_copy(
        update={
            "relevance_model": model_id,
            "enable_durable_recovery": False,
        },
    )

    candidate = evaluation.RecordingLLM(
        evaluation.create_relevance_llm(candidate_settings),
    )

    controller = InferenceController(candidate_settings)

    try:
        assessments = extract_skills(
            postings=[posting],
            llm=candidate,
            settings=candidate_settings,
            controller=controller,
            budget=InferenceBudget(
                max_calls=candidate_settings.skill_max_model_calls,
            ),
        )

        report["assessments"] = [
            {
                "posting_id": assessment.posting_id,
                "execution_status": assessment.execution_status,
                "verified_skills": len(assessment.skills),
                "rejected_mentions": assessment.rejected_mentions,
                "failure_reason": assessment.failure_reason,
            }
            for assessment in assessments
        ]
    finally:
        report["invocations"] = identity_summary(candidate.invocations)

        report["skill_inference_statistics"] = dict(
            controller.stage_statistics("InferenceTask.SKILLS"),
        )

        report["wall_clock_seconds"] = round(
            (datetime.now(UTC) - started).total_seconds(),
            3,
        )

        destination = probe_directory(output_root, model_id)

        (destination / "probe_result.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

    print("Single-posting skill-identity probe (live)")
    print(f"  model      : {model_id}")
    print(f"  posting    : {posting_id} ({posting.title})")

    for assessment in assessments:
        print(
            f"  assessment : {assessment.execution_status} | "
            f"skills={len(assessment.skills)} | "
            f"rejected={assessment.rejected_mentions} | "
            f"reason={assessment.failure_reason!r}",
        )

    for invocation in report["invocations"]:
        print(
            "  invocation : "
            f"schema_valid={invocation['schema_valid']} | "
            f"extractions={invocation.get('extraction_count', 'n/a')} | "
            f"returned={invocation.get('returned_posting_ids', 'n/a')}",
        )

    print(f"  artifacts  : {destination}")

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Single-posting skill-identity diagnostic probe over the "
            "frozen dataset. Dry-run by default; explicit --live "
            "authorization is required for provider inference."
        ),
    )

    parser.add_argument(
        "--model",
        default=CANDIDATE_MODEL_DEFAULT,
        help=f"Candidate model identifier (default: {CANDIDATE_MODEL_DEFAULT}).",
    )

    parser.add_argument(
        "--thread-id",
        default=FROZEN_THREAD_DEFAULT,
        help=f"Frozen historical thread UUID (default: {FROZEN_THREAD_DEFAULT}).",
    )

    parser.add_argument(
        "--posting-id",
        default=FAILED_POSTING_DEFAULT,
        help=(
            "Frozen posting to probe "
            f"(default: {FAILED_POSTING_DEFAULT}, the Stage 2 failure)."
        ),
    )

    parser.add_argument(
        "--live",
        action="store_true",
        help="Explicitly authorize live provider inference (Groq).",
    )

    parser.add_argument(
        "--output-root",
        default="artifacts/diagnostics/skill_identity",
        help="Isolated root for probe artifacts.",
    )

    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)

    return run_probe(
        model_id=args.model,
        thread_id=args.thread_id,
        posting_id=args.posting_id,
        live=args.live,
        output_root=Path(args.output_root),
    )


if __name__ == "__main__":
    raise SystemExit(main())
