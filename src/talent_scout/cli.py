# ruff: noqa: E402
from dotenv import load_dotenv

load_dotenv(override=True)

import argparse
import json
import logging
from uuid import uuid4

from langgraph.types import Command

from talent_scout.config import get_settings
from talent_scout.graph.builder import build_graph
from talent_scout.schemas.search import SearchPlan


def configure_logging() -> None:
    """Configure application-level logging."""

    settings = get_settings()

    logging.basicConfig(
        level=getattr(
            logging,
            settings.log_level,
        ),
        format=("%(asctime)s | %(levelname)s | %(name)s | %(message)s"),
    )


def print_header() -> None:
    print("=" * 64)
    print("TALENTSCOUT | TALENT MARKET RESEARCH AGENT")
    print("Phase 1 - Hiring Intake and Search Planning")
    print("=" * 64)


def print_search_plan(plan: SearchPlan) -> None:
    """Display the validated search plan."""

    print("\n" + "=" * 64)
    print("VALIDATED SEARCH PLAN")
    print("=" * 64)

    print(plan.model_dump_json(indent=2))


def print_run_notes(result: dict) -> None:
    """Display clarification history and assumptions."""

    history = result.get(
        "clarification_history",
        [],
    )

    notes = {
        "clarification_rounds": result.get(
            "clarification_rounds",
            0,
        ),
        "clarifications": [entry.model_dump(mode="json") for entry in history],
        "assumptions": result.get(
            "assumptions",
            [],
        ),
    }

    print("\n" + "=" * 64)
    print("RUN NOTES")
    print("=" * 64)

    print(
        json.dumps(
            notes,
            indent=2,
            ensure_ascii=False,
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=("TalentScout hiring request and search planning agent.")
    )

    parser.add_argument(
        "request",
        nargs="?",
        help="Natural-language hiring request.",
    )

    args = parser.parse_args()

    try:
        configure_logging()
        print_header()

        request = (
            args.request if args.request is not None else input("\nHiring request: ")
        ).strip()

        if not request:
            print("[ERROR] A hiring request is required.")
            return 2

        graph = build_graph()

        thread_id = str(uuid4())

        config = {
            "configurable": {
                "thread_id": thread_id,
            }
        }

        initial_state = {
            "raw_request": request,
            "clarification_questions": [],
            "clarification_history": [],
            "clarification_rounds": 0,
            "assumptions": [],
            "errors": [],
            "status": "intake",
        }

        print(f"\nThread ID: {thread_id}")
        print(f"Request: {request}")
        print("\nAssessing hiring requirements...")

        result = graph.invoke(
            initial_state,
            config=config,
        )

        # Native human-in-the-loop interaction loop.

        while result.get("__interrupt__"):
            interruptions = result["__interrupt__"]

            pending = interruptions[0].value

            if pending.get("kind") != "clarification":
                print("[ERROR] Unsupported interruption type.")
                return 1

            questions = pending["questions"]
            round_number = pending["round"]

            print("\n" + "-" * 64)
            print(f"CLARIFICATION ROUND {round_number}")
            print("-" * 64)

            print("Additional information is needed before market research can begin.")

            answers: list[str] = []

            for index, question in enumerate(
                questions,
                start=1,
            ):
                print(f"\n{index}. {question}")

                answer = input("> ").strip()

                answers.append(answer)

            print("\nResuming checkpointed execution...")
            print(f"Thread ID: {thread_id}")

            result = graph.invoke(
                Command(resume=answers),
                config=config,
            )

        status = result.get(
            "status",
            "failed",
        )

        print(f"\nFinal status: {status}")

        if status != "ready":
            for error in result.get("errors", []):
                print(f"[ERROR] {error}")

            print_run_notes(result)

            return 1

        plan = result["search_plan"]

        print_search_plan(plan)
        print_run_notes(result)

        print("\n" + "=" * 64)
        print("PHASE 1 EXECUTION: SUCCESS")
        print("Search plan ready for jobs retrieval.")
        print("=" * 64)

        return 0

    except (KeyboardInterrupt, EOFError):
        print("\nExecution cancelled by user.")
        return 130

    except Exception as exc:
        print(f"\n[ERROR] Unexpected application failure: {type(exc).__name__}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
