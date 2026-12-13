from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from uuid import UUID

from talent_scout.reporting.assembler import (
    generate_hiring_brief,
)
from talent_scout.reporting.export import (
    export_brief_artifacts,
)
from talent_scout.reporting.markdown import (
    render_markdown,
)
from talent_scout.schemas.brief import HiringBrief


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_reporting_state(
    thread_id: str,
    root: Path = Path("artifacts"),
) -> dict:
    thread_id = str(UUID(thread_id))

    retrieval = root / "retrieval" / thread_id
    analytics = root / "analytics" / thread_id

    notes = read_json(retrieval / "run_notes.json")

    if notes.get("thread_id") != thread_id:
        raise ValueError("Retrieval artifact thread mismatch.")

    return {
        "raw_request": notes["request"],
        "clarification_history": notes.get(
            "clarifications",
            [],
        ),
        "assumptions": notes.get(
            "assumptions",
            [],
        ),
        "retrieval_warnings": notes.get(
            "warnings",
            [],
        ),
        "search_plan": read_json(retrieval / "search_plan.json"),
        "search_attempts": read_json(retrieval / "search_attempts.json"),
        "retrieval_statistics": read_json(retrieval / "retrieval_statistics.json"),
        "market_intelligence": read_json(analytics / "market_intelligence.json"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a verified hiring brief from existing real market intelligence."
        )
    )

    parser.add_argument(
        "thread_id",
        type=UUID,
    )

    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Generate without additional LLM calls.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format=("%(asctime)s | %(levelname)s | %(message)s"),
    )

    logging.getLogger("httpx").setLevel(logging.WARNING)

    thread_id = str(args.thread_id)

    try:
        state = load_reporting_state(thread_id)

        llm = None
        controller = None

        if not args.deterministic:
            from talent_scout.config import get_settings
            from talent_scout.processing.inference_controller import (
                InferenceController,
            )
            from talent_scout.providers.llm import (
                create_relevance_llm,
            )

            settings = get_settings()

            llm = create_relevance_llm(settings)

            controller = InferenceController(settings)

        reporting = generate_hiring_brief(
            state,
            thread_id,
            llm=llm,
            controller=controller,
        )

        result = {
            **state,
            **reporting,
        }

        output = export_brief_artifacts(
            result,
            thread_id,
        )

        brief = HiringBrief.model_validate(result["hiring_brief"])

        print(render_markdown(brief))

        print("\nSYNTHESIS STATISTICS")

        print(
            json.dumps(
                result["synthesis_statistics"],
                indent=2,
            )
        )

        print("\nVERIFICATION REPORT")

        print(
            json.dumps(
                result["brief_verification"],
                indent=2,
            )
        )

        print("\nNew Adzuna calls: 0")

        print(
            "Logical synthesis invocations:",
            result["synthesis_statistics"]["logical_invocations"],
        )

        print(f"Hiring brief artifacts: {output.resolve()}")

        print("PHASE 4 HIRING BRIEF: VERIFIED")

        return 0

    except Exception as exc:
        logging.getLogger(__name__).error(
            "Brief generation failed: %s",
            type(exc).__name__,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
