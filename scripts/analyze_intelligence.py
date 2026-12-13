from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from uuid import UUID

from talent_scout.analytics.export import (
    export_intelligence_artifacts,
)
from talent_scout.cli import print_market_intelligence
from talent_scout.config import get_settings
from talent_scout.graph.nodes.analytics import (
    analyze_market_node,
    extract_skills_node,
    finalize_intelligence_node,
)
from talent_scout.processing.inference_controller import (
    InferenceController,
)
from talent_scout.providers.llm import create_relevance_llm
from talent_scout.schemas.search import SearchPlan


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=("Generate market intelligence from stored retrieval data.")
    )

    parser.add_argument("thread_id", type=UUID)

    parser.add_argument(
        "--max-calls",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if args.max_calls is not None and not 1 <= args.max_calls <= 500:
        parser.error("--max-calls must be between 1 and 500.")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    root = Path(__file__).resolve().parents[1]

    thread_id = str(args.thread_id)

    source = root / "artifacts" / "retrieval" / thread_id

    if not source.is_dir():
        parser.error("Retrieval artifact directory not found.")

    settings = get_settings()

    if args.max_calls is not None:
        settings = settings.model_copy(
            update={
                "skill_max_model_calls": args.max_calls,
            }
        )

    plan = SearchPlan.model_validate(read_json(source / "search_plan.json"))

    attempts = read_json(source / "search_attempts.json")

    notes_path = source / "run_notes.json"

    notes = read_json(notes_path) if notes_path.exists() else {}

    state = {
        "search_plan": plan,
        "raw_postings": read_json(source / "raw_postings.json"),
        "relevant_postings": read_json(source / "relevant_postings.json"),
        "occupational_postings": read_json(source / "occupational_postings.json"),
        "retrieval_statistics": read_json(source / "retrieval_statistics.json"),
        "retrieval_warnings": notes.get(
            "warnings",
            notes.get("retrieval_warnings", []),
        ),
        "active_lookback_days": max(
            (attempt["lookback_days"] for attempt in attempts),
            default=plan.lookback_days,
        ),
    }

    state.update(analyze_market_node(state))

    controller = InferenceController(settings)

    llm = create_relevance_llm(settings)

    state.update(
        extract_skills_node(
            state,
            llm,
            settings,
            controller,
        )
    )

    state.update(finalize_intelligence_node(state))

    output = export_intelligence_artifacts(
        result=state,
        thread_id=thread_id,
        root=root / "artifacts",
    )

    print_market_intelligence(state)

    print("\nNew Adzuna calls: 0")

    print(
        "New skill LLM calls:",
        state["skill_inference_statistics"]["used_calls"],
    )

    print("Intelligence artifacts:", output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
