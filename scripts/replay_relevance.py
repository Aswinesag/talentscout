import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from uuid import uuid4

from talent_scout.config import get_settings
from talent_scout.processing.cohorts import (
    build_cohorts,
)
from talent_scout.processing.inference_budget import (
    InferenceBudget,
)
from talent_scout.processing.relevance import (
    evaluate_relevance,
)
from talent_scout.providers.llm import (
    create_relevance_llm,
)
from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.search import SearchPlan

logger = logging.getLogger(__name__)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(
    path: Path,
    content,
) -> None:
    path.write_text(
        json.dumps(
            content,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def compare_decisions(
    previous: list[dict],
    current: list[dict],
) -> dict:
    old_index = {item["posting_id"]: item for item in previous}

    transitions: Counter = Counter()
    changes: list[dict] = []

    for item in current:
        posting_id = item["posting_id"]

        old = old_index.get(posting_id)

        if old is None:
            continue

        old_verdict = old["verdict"]
        new_verdict = item["verdict"]

        transitions[f"{old_verdict} -> {new_verdict}"] += 1

        if old_verdict != new_verdict:
            changes.append(
                {
                    "posting_id": posting_id,
                    "previous_verdict": old_verdict,
                    "current_verdict": new_verdict,
                    "previous_reason": old.get("reason"),
                    "current_reason": item.get("reason"),
                    "occupational_verdict": item.get("occupational_verdict"),
                }
            )

    return {
        "previous_distribution": dict(Counter(item["verdict"] for item in previous)),
        "current_distribution": dict(Counter(item["verdict"] for item in current)),
        "transitions": dict(transitions),
        "changed_decisions": len(changes),
        "changes": changes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=("Replay relevance classification using stored real postings.")
    )

    parser.add_argument("thread_id")

    parser.add_argument(
        "--model",
        default=None,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--max-calls",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")

    if args.max_calls is not None and args.max_calls < 1:
        parser.error("--max-calls must be positive.")

    logging.basicConfig(
        level=logging.INFO,
        format=("%(asctime)s | %(levelname)s | %(name)s | %(message)s"),
    )

    logging.getLogger("httpx").setLevel(logging.WARNING)

    logging.getLogger("httpcore").setLevel(logging.WARNING)

    source_dir = Path("artifacts") / "retrieval" / args.thread_id

    if not source_dir.is_dir():
        print("[ERROR] Retrieval artifact directory not found.")

        return 1

    settings = get_settings()

    if args.model:
        settings = settings.model_copy(update={"relevance_model": args.model})

    plan = SearchPlan.model_validate(read_json(source_dir / "search_plan.json"))

    postings = [
        JobPosting.model_validate(record)
        for record in read_json(source_dir / "raw_postings.json")
    ]

    previous_decisions = read_json(source_dir / "relevance_decisions.json")

    if args.limit is not None:
        postings = postings[: args.limit]

    selected_ids = {posting.posting_id for posting in postings}

    previous_decisions = [
        decision
        for decision in previous_decisions
        if decision["posting_id"] in selected_ids
    ]

    model_name = settings.relevance_model.strip() or settings.groq_model

    print("=" * 70)
    print("TALENTSCOUT | RELEVANCE REPLAY")
    print("=" * 70)

    print(f"Role: {plan.primary_title}")
    print(f"Location: {plan.location}")
    print(f"Stored postings: {len(postings)}")
    print(f"Relevance model: {model_name}")

    llm = create_relevance_llm(settings)

    budget = InferenceBudget(
        max_calls=(args.max_calls or settings.relevance_max_model_calls)
    )

    decisions = evaluate_relevance(
        postings=postings,
        plan=plan,
        llm=llm,
        batch_size=(settings.relevance_batch_size),
        max_batch_characters=(settings.relevance_max_batch_characters),
        budget=budget,
        max_attempts=(settings.relevance_max_attempts),
    )

    serialized = [decision.model_dump(mode="json") for decision in decisions]

    cohorts = build_cohorts(
        postings,
        decisions,
    )

    comparison = compare_decisions(
        previous_decisions,
        serialized,
    )

    output_dir = Path("artifacts") / "replays" / args.thread_id / str(uuid4())

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    files = {
        "relevance_decisions.json": serialized,
        "comparison.json": comparison,
        "cohort_statistics.json": (cohorts.statistics()),
        "relevant_postings.json": [
            posting.model_dump(mode="json") for posting in cohorts.exact
        ],
        "occupational_postings.json": [
            posting.model_dump(mode="json") for posting in cohorts.occupational
        ],
        "inference_statistics.json": (budget.as_dict()),
        "replay_metadata.json": {
            "source_thread_id": args.thread_id,
            "model": model_name,
            "policy_version": "2.1",
            "postings_evaluated": len(postings),
            "adzuna_calls": 0,
        },
    }

    for filename, content in files.items():
        write_json(
            output_dir / filename,
            content,
        )

    summary = {
        "previous": comparison["previous_distribution"],
        "current": comparison["current_distribution"],
        "transitions": comparison["transitions"],
        "cohorts": cohorts.statistics(),
        "inference": budget.as_dict(),
    }

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(f"\nReplay artifacts: {output_dir.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
