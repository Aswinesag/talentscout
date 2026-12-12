import argparse
import json
import logging
from pathlib import Path
from uuid import uuid4

from langgraph.types import Command

from talent_scout.config import get_settings
from talent_scout.graph.builder import build_graph


def configure_logging() -> None:
    settings = get_settings()

    logging.basicConfig(
        level=getattr(
            logging,
            settings.log_level,
            logging.INFO,
        ),
        format=("%(asctime)s | %(levelname)s | %(name)s | %(message)s"),
    )

    # Adzuna credentials are query parameters.
    # Prevent HTTP request URLs from appearing in logs.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    logging.getLogger("httpcore").setLevel(logging.WARNING)


def print_section(title: str) -> None:
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


def print_run_notes(result: dict) -> None:
    print_section("RUN NOTES")

    notes = {
        "clarification_rounds": result.get(
            "clarification_rounds",
            0,
        ),
        "clarifications": [
            entry.model_dump(mode="json")
            for entry in result.get(
                "clarification_history",
                [],
            )
        ],
        "assumptions": result.get(
            "assumptions",
            [],
        ),
        "retrieval_warnings": result.get(
            "retrieval_warnings",
            [],
        ),
    }

    print(
        json.dumps(
            notes,
            indent=2,
            ensure_ascii=False,
        )
    )


def print_retrieval_results(
    result: dict,
) -> None:
    print_section("RETRIEVAL STATISTICS")

    print(
        json.dumps(
            result.get(
                "retrieval_statistics",
                {},
            ),
            indent=2,
        )
    )
    print_section("ANALYTICAL COHORTS")

    print(
        json.dumps(
            result.get(
                "cohort_statistics",
                {},
            ),
            indent=2,
        )
    )

    print_section("RELEVANCE INFERENCE")

    print(
        json.dumps(
            result.get(
                "relevance_inference_statistics",
                {},
            ),
            indent=2,
        )
    )
    print_section("RELEVANT POSTING PREVIEW")

    postings = result.get(
        "relevant_postings",
        [],
    )

    if not postings:
        print("No confirmed relevant postings were collected.")
        return

    for index, posting in enumerate(
        postings[:5],
        start=1,
    ):
        print(f"\n{index}. {posting['title']}")
        print(f"   Company: {posting.get('company') or 'Unknown'}")
        print(f"   Location: {posting.get('location') or 'Unknown'}")
        print(f"   Posting ID: {posting['posting_id']}")
        print(f"   Source: {posting.get('source_url') or 'Unavailable'}")


def export_retrieval_artifacts(
    result: dict,
    thread_id: str,
) -> Path:
    output_dir = Path("artifacts") / "retrieval" / thread_id

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    files = {
        "search_plan.json": (result["search_plan"].model_dump(mode="json")),
        "raw_postings.json": result.get(
            "raw_postings",
            [],
        ),
        "relevant_postings.json": result.get(
            "relevant_postings",
            [],
        ),
        "relevance_decisions.json": result.get(
            "relevance_decisions",
            [],
        ),
        "search_attempts.json": result.get(
            "search_attempts",
            [],
        ),
        "retrieval_statistics.json": result.get(
            "retrieval_statistics",
            {},
        ),
        "occupational_postings.json": result.get(
            "occupational_postings",
            [],
        ),
        "cohort_statistics.json": result.get(
            "cohort_statistics",
            {},
        ),
        "relevance_inference_statistics.json": result.get(
            "relevance_inference_statistics",
            {},
        ),
        "run_notes.json": {
            "thread_id": thread_id,
            "request": result.get("raw_request"),
            "status": result.get("status"),
            "clarifications": [
                entry.model_dump(mode="json")
                for entry in result.get(
                    "clarification_history",
                    [],
                )
            ],
            "assumptions": result.get(
                "assumptions",
                [],
            ),
            "warnings": result.get(
                "retrieval_warnings",
                [],
            ),
            "relevance_policy_version": "2.1",
            "relevance_halted_reason": result.get("relevance_halted_reason"),
        },
    }

    for filename, content in files.items():
        (output_dir / filename).write_text(
            json.dumps(
                content,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    return output_dir


def main() -> int:
    configure_logging()

    parser = argparse.ArgumentParser(
        description=("TalentScout talent market research agent")
    )

    parser.add_argument(
        "request",
        nargs="?",
        help="Natural-language hiring request.",
    )

    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Execute only Phase 1 hiring intake.",
    )

    args = parser.parse_args()

    print_section("TALENTSCOUT | TALENT MARKET RESEARCH AGENT")

    print(
        "Phase 1 - Hiring Intake and Search Planning"
        if args.plan_only
        else "Phase 2 - Autonomous Jobs Retrieval"
    )

    try:
        raw_request = (
            args.request if args.request is not None else input("\nHiring request: ")
        ).strip()

        if not raw_request:
            print("[ERROR] Hiring request cannot be empty.")
            return 2

        graph = build_graph(
            enable_retrieval=not args.plan_only,
        )

        thread_id = str(uuid4())

        config = {
            "configurable": {
                "thread_id": thread_id,
            },
            "recursion_limit": 50,
        }

        initial_state = {
            "raw_request": raw_request,
            "clarification_questions": [],
            "clarification_history": [],
            "clarification_rounds": 0,
            "assumptions": [],
            "errors": [],
            "status": "intake",
        }

        print(f"\nThread ID: {thread_id}")
        print(f"Request: {raw_request}")
        print("\nAssessing hiring requirements...")

        result = graph.invoke(
            initial_state,
            config=config,
        )

        while result.get("__interrupt__"):
            interruption = result["__interrupt__"][0].value

            if interruption.get("kind") != "clarification":
                print("[ERROR] Unknown interruption type.")
                return 1

            print_section(f"CLARIFICATION ROUND {interruption['round']}")

            answers = []

            for index, question in enumerate(
                interruption["questions"],
                start=1,
            ):
                print(f"\n{index}. {question}")
                answers.append(input("> ").strip())

            print("\nResuming checkpointed execution...")
            print(f"Thread ID: {thread_id}")

            result = graph.invoke(
                Command(resume=answers),
                config=config,
            )

        status = result.get("status")

        print(f"\nFinal status: {status}")

        if "search_plan" in result:
            print_section("VALIDATED SEARCH PLAN")

            print(result["search_plan"].model_dump_json(indent=2))

        if status in {"failed", "needs_input"}:
            for error in result.get("errors", []):
                print(f"[ERROR] {error}")

            print_run_notes(result)
            return 1

        if args.plan_only:
            if status != "ready":
                return 1

            print_run_notes(result)
            print_section("PHASE 1 EXECUTION: SUCCESS")

            return 0

        if status not in {
            "retrieval_complete",
            "retrieval_limited",
        }:
            print("[ERROR] Unexpected final status.")
            return 1

        print_retrieval_results(result)
        print_run_notes(result)

        output_dir = export_retrieval_artifacts(
            result,
            thread_id,
        )

        print_section("RETRIEVAL ARTIFACTS")
        print(output_dir.resolve())

        if status == "retrieval_limited":
            print_section("PHASE 2 EXECUTION: LIMITED EVIDENCE")
        else:
            print_section("PHASE 2 EXECUTION: SUCCESS")

        return 0

    except (KeyboardInterrupt, EOFError):
        print("\nExecution cancelled.")
        return 130

    except Exception as exc:
        print(f"[ERROR] Execution failed: {type(exc).__name__}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
