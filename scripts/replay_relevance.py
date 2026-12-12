from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from uuid import UUID, uuid4

from talent_scout.config import get_settings
from talent_scout.processing.assessment_cache import (
    assessment_statistics,
)
from talent_scout.processing.cohorts import build_cohorts
from talent_scout.processing.inference_budget import (
    InferenceBudget,
)
from talent_scout.processing.inference_controller import (
    InferenceController,
)
from talent_scout.processing.persistence import (
    atomic_write_json,
)
from talent_scout.processing.relevance import (
    evaluate_relevance,
)
from talent_scout.processing.replay_checkpoint import (
    ReplayCheckpoint,
    fingerprint_payload,
)
from talent_scout.providers.llm import (
    create_relevance_llm,
)
from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.search import SearchPlan


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare_decisions(
    previous: list[dict],
    current: list[dict],
) -> dict:

    old_index = {item["posting_id"]: item for item in previous}

    transitions = Counter()
    changes = []

    for item in current:
        old = old_index.get(item["posting_id"])

        if old is None:
            continue

        if item.get("execution_status") != "completed":
            transitions["assessment incomplete"] += 1
            continue

        old_verdict = old["verdict"]
        new_verdict = item["verdict"]

        transitions[f"{old_verdict} -> {new_verdict}"] += 1

        if old_verdict != new_verdict:
            changes.append(
                {
                    "posting_id": item["posting_id"],
                    "previous_verdict": old_verdict,
                    "current_verdict": new_verdict,
                    "previous_reason": old.get("reason"),
                    "current_reason": item.get("reason"),
                }
            )

    return {
        "previous_distribution": dict(Counter(item["verdict"] for item in previous)),
        "current_distribution": dict(
            Counter(
                item["verdict"]
                for item in current
                if item.get("execution_status") == "completed"
            )
        ),
        "transitions": dict(transitions),
        "changed_decisions": len(changes),
        "changes": changes,
    }


def main() -> int:

    parser = argparse.ArgumentParser(
        description=("Replay relevance assessments using stored real job postings.")
    )

    parser.add_argument("thread_id")
    parser.add_argument("--model")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--resume")

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")

    if args.max_calls is not None and args.max_calls < 1:
        parser.error("--max-calls must be positive.")

    try:
        thread_id = str(UUID(args.thread_id))

        replay_id = str(UUID(args.resume)) if args.resume else str(uuid4())

    except ValueError:
        parser.error("Invalid thread or replay UUID.")

    logging.basicConfig(
        level=logging.INFO,
        format=("%(asctime)s | %(levelname)s | %(name)s | %(message)s"),
    )

    logging.getLogger("httpx").setLevel(logging.WARNING)

    logging.getLogger("httpcore").setLevel(logging.WARNING)

    source_dir = Path("artifacts") / "retrieval" / thread_id

    if not source_dir.is_dir():
        print("[ERROR] Retrieval artifacts not found.")
        return 1

    output_dir = Path("artifacts") / "replays" / thread_id / replay_id

    settings = get_settings()

    if args.model:
        settings = settings.model_copy(
            update={
                "relevance_model": args.model,
            }
        )

    model_name = settings.relevance_model.strip() or settings.groq_model

    plan = SearchPlan.model_validate(read_json(source_dir / "search_plan.json"))

    postings = [
        JobPosting.model_validate(record)
        for record in read_json(source_dir / "raw_postings.json")
    ]

    if args.limit is not None:
        postings = postings[: args.limit]

    selected_ids = {posting.posting_id for posting in postings}

    previous = [
        record
        for record in read_json(source_dir / "relevance_decisions.json")
        if record["posting_id"] in selected_ids
    ]

    fingerprint = fingerprint_payload(
        {
            "plan": plan.model_dump(mode="json"),
            "postings": [posting.model_dump(mode="json") for posting in postings],
            "model": model_name,
            "policy_version": "2.1",
            "batch_size": settings.relevance_batch_size,
            "max_batch_characters": (settings.relevance_max_batch_characters),
            "max_attempts": (settings.relevance_max_attempts),
        }
    )

    if args.resume:
        if not output_dir.is_dir():
            print("[ERROR] Replay directory not found.")
            return 1

    else:
        output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

    checkpoint = ReplayCheckpoint(
        path=output_dir / "checkpoint.json",
        fingerprint=fingerprint,
        resume=bool(args.resume),
    )

    pending = [
        posting
        for posting in postings
        if posting.posting_id not in checkpoint.decisions
    ]

    max_calls = args.max_calls or settings.relevance_max_model_calls

    previous_calls = checkpoint.inference.get("used_calls", 0)

    if previous_calls > max_calls:
        parser.error(
            "--max-calls cannot be smaller than the previously consumed call budget."
        )

    budget = InferenceBudget(
        max_calls=max_calls,
        used_calls=previous_calls,
    )

    controller = InferenceController(settings)

    print("=" * 70)
    print("TALENTSCOUT | RESUMABLE RELEVANCE REPLAY")
    print("=" * 70)

    print(f"Replay ID: {replay_id}")
    print(f"Role: {plan.primary_title}")
    print(f"Location: {plan.location}")
    print(f"Model: {model_name}")
    print(f"Stored postings: {len(postings)}")
    print(f"Completed cache: {len(checkpoint.decisions)}")
    print(f"Pending evaluation: {len(pending)}")
    print(f"Remaining model calls: {budget.remaining_calls}")
    print(f"Checkpoint: {checkpoint.path.resolve()}")

    def persist_batch(decisions):

        checkpoint.update(
            decisions=decisions,
            inference={
                **budget.as_dict(),
                **controller.statistics(),
            },
        )

    try:
        if pending:
            llm = create_relevance_llm(settings)

            evaluate_relevance(
                postings=pending,
                plan=plan,
                llm=llm,
                batch_size=(settings.relevance_batch_size),
                max_batch_characters=(settings.relevance_max_batch_characters),
                budget=budget,
                max_attempts=(settings.relevance_max_attempts),
                controller=controller,
                on_batch_complete=persist_batch,
            )

    except KeyboardInterrupt:
        checkpoint.inference = {
            **budget.as_dict(),
            **controller.statistics(),
        }

        checkpoint.save()

        print("\nReplay interrupted.")
        print("Completed batches have been preserved.")
        print(f"Resume ID: {replay_id}")

        return 130

    decisions = [checkpoint.decisions[posting.posting_id] for posting in postings]

    serialized = [decision.model_dump(mode="json") for decision in decisions]

    cohorts = build_cohorts(
        postings,
        decisions,
    )

    execution = assessment_statistics(decisions)

    comparison = compare_decisions(
        previous,
        serialized,
    )

    inference = {
        **budget.as_dict(),
        **controller.statistics(),
    }

    checkpoint.inference = inference
    checkpoint.save()

    files = {
        "relevance_decisions.json": serialized,
        "comparison.json": comparison,
        "cohort_statistics.json": {
            **cohorts.statistics(),
            **execution,
        },
        "relevant_postings.json": [
            posting.model_dump(mode="json") for posting in cohorts.exact
        ],
        "occupational_postings.json": [
            posting.model_dump(mode="json") for posting in cohorts.occupational
        ],
        "inference_statistics.json": inference,
        "replay_metadata.json": {
            "source_thread_id": thread_id,
            "replay_id": replay_id,
            "model": model_name,
            "policy_version": "2.1",
            "postings_selected": len(postings),
            "adzuna_calls": 0,
            "complete": (
                execution["failed_assessments"] == 0
                and execution["pending_assessments"] == 0
            ),
        },
    }

    for filename, content in files.items():
        atomic_write_json(
            output_dir / filename,
            content,
        )

    summary = {
        "previous": comparison["previous_distribution"],
        "current": comparison["current_distribution"],
        "transitions": comparison["transitions"],
        "cohorts": cohorts.statistics(),
        "execution": execution,
        "inference": inference,
    }

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(f"\nReplay artifacts: {output_dir.resolve()}")

    if execution["failed_assessments"] or execution["pending_assessments"]:
        print("Replay incomplete. Resume is available.")
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
