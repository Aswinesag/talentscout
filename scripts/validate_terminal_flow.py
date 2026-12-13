from __future__ import annotations

import argparse
import json
from pathlib import Path
from uuid import UUID, uuid4

from talent_scout.cli import handle_terminal_result
from talent_scout.schemas.clarification import (
    ClarificationRound,
)
from talent_scout.schemas.intelligence import (
    MarketIntelligence,
)
from talent_scout.schemas.search import SearchPlan


def read_json(path: Path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate CLI terminal handling using "
            "previously generated real artifacts."
        )
    )

    parser.add_argument("thread_id", type=UUID)
    args = parser.parse_args()

    root = Path("artifacts")
    source_id = str(args.thread_id)

    retrieval = root / "retrieval" / source_id
    analytics = root / "analytics" / source_id

    if not retrieval.is_dir():
        parser.error("Retrieval artifacts not found.")

    if not analytics.is_dir():
        parser.error("Analytics artifacts not found.")

    notes = read_json(
        retrieval / "run_notes.json"
    )

    statistics = read_json(
        retrieval / "retrieval_statistics.json"
    )

    intelligence = MarketIntelligence.model_validate(
        read_json(
            analytics / "market_intelligence.json"
        )
    )

    manifest = read_json(
        analytics / "manifest.json"
    )

    result = {
        "raw_request": notes.get("request"),
        "search_plan": SearchPlan.model_validate(
            read_json(
                retrieval / "search_plan.json"
            )
        ),
        "status": (
            "retrieval_complete"
            if statistics["coverage"] in {
                "target_met",
                "sufficient",
            }
            else "retrieval_limited"
        ),
        "raw_postings": read_json(
            retrieval / "raw_postings.json"
        ),
        "relevant_postings": read_json(
            retrieval / "relevant_postings.json"
        ),
        "occupational_postings": read_json(
            retrieval / "occupational_postings.json"
        ),
        "relevance_decisions": read_json(
            retrieval / "relevance_decisions.json"
        ),
        "search_attempts": read_json(
            retrieval / "search_attempts.json"
        ),
        "retrieval_statistics": statistics,
        "cohort_statistics": read_json(
            retrieval / "cohort_statistics.json"
        ),
        "relevance_inference_statistics": read_json(
            retrieval
            / "relevance_inference_statistics.json"
        ),
        "clarification_history": [
            ClarificationRound.model_validate(record)
            for record in notes.get("clarifications", [])
        ],
        "clarification_rounds": len(
            notes.get("clarifications", [])
        ),
        "assumptions": notes.get("assumptions", []),
        "retrieval_warnings": notes.get(
            "warnings",
            notes.get("retrieval_warnings", []),
        ),
        "active_lookback_days": (
            intelligence.market.context.lookback_days
        ),
        "errors": [],
        "market_intelligence": intelligence.model_dump(
            mode="json"
        ),
        "analytics_status": manifest["analytics_status"],
        "skill_assessments": read_json(
            analytics / "skill_assessments.json"
        ),
        "skill_inference_statistics": (
            intelligence.skill_inference_statistics
        ),
    }

    validation_id = str(uuid4())

    result["assumptions"].append(
        "Terminal-flow validation replay of stored "
        f"artifacts from thread {source_id}; "
        "no fresh retrieval or inference performed."
    )

    print(f"Source thread: {source_id}")
    print(f"Validation thread: {validation_id}")

    code = handle_terminal_result(
        result,
        validation_id,
    )

    if code != 0:
        return code

    retrieval_output = (
        root / "retrieval" / validation_id
    )

    analytics_output = (
        root / "analytics" / validation_id
    )

    required_files = (
        retrieval_output / "search_plan.json",
        retrieval_output / "retrieval_statistics.json",
        retrieval_output / "run_notes.json",
        analytics_output / "market_intelligence.json",
        analytics_output / "skill_assessments.json",
        analytics_output / "manifest.json",
    )

    missing = [
        path for path in required_files
        if not path.is_file()
    ]

    if missing:
        print("[ERROR] Missing exported artifacts:")

        for path in missing:
            print(path)

        return 1

    MarketIntelligence.model_validate(
        read_json(
            analytics_output / "market_intelligence.json"
        )
    )

    print("\nTERMINAL FLOW VALIDATION: PASSED")
    print("New Adzuna calls: 0")
    print("New LLM calls: 0")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())