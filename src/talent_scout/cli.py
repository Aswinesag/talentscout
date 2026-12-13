import argparse
import json
import logging
from pathlib import Path
from uuid import uuid4

from langgraph.types import Command

from talent_scout.analytics.export import (
    export_intelligence_artifacts,
)
from talent_scout.config import get_settings
from talent_scout.graph.builder import build_graph
from talent_scout.processing.persistence import atomic_write_json
from talent_scout.schemas.intelligence import (
    MarketIntelligence,
)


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

    files = {
        "search_plan.json": result["search_plan"].model_dump(mode="json"),
        "raw_postings.json": result.get("raw_postings", []),
        "relevant_postings.json": result.get("relevant_postings", []),
        "occupational_postings.json": result.get("occupational_postings", []),
        "relevance_decisions.json": result.get("relevance_decisions", []),
        "search_attempts.json": result.get("search_attempts", []),
        "retrieval_statistics.json": result.get("retrieval_statistics", {}),
        "cohort_statistics.json": result.get("cohort_statistics", {}),
        "relevance_inference_statistics.json": result.get(
            "relevance_inference_statistics", {}
        ),
        "run_notes.json": {
            "thread_id": thread_id,
            "request": result.get("raw_request"),
            "status": result.get("status"),
            "analytics_status": result.get("analytics_status"),
            "clarifications": [
                entry.model_dump(mode="json")
                for entry in result.get("clarification_history", [])
            ],
            "clarification_rounds": result.get("clarification_rounds", 0),
            "assumptions": result.get("assumptions", []),
            "warnings": result.get("retrieval_warnings", []),
            "errors": result.get("errors", []),
            "active_lookback_days": result.get(
                "active_lookback_days",
                result["search_plan"].lookback_days,
            ),
            "relevance_policy_version": "2.1",
            "relevance_halted_reason": result.get("relevance_halted_reason"),
        },
    }

    for filename, content in files.items():
        atomic_write_json(output_dir / filename, content)

    return output_dir


def print_market_intelligence(result: dict) -> None:
    intelligence = MarketIntelligence.model_validate(result["market_intelligence"])

    print_section("MARKET INTELLIGENCE")

    print(
        "Analytics status:",
        result.get("analytics_status"),
    )

    print(
        "Hiring outlook:",
        intelligence.outlook.outlook,
    )

    print(
        "Outlook confidence:",
        intelligence.outlook.confidence,
    )

    print(
        "Reason:",
        intelligence.outlook.reason,
    )

    print(
        "Methodology:",
        intelligence.outlook.methodology,
    )

    for analytics, skills, confidence in [
        (
            intelligence.market.exact_match,
            intelligence.exact_match_skills,
            intelligence.exact_match_confidence,
        ),
        (
            intelligence.market.occupational,
            intelligence.occupational_skills,
            intelligence.occupational_confidence,
        ),
    ]:
        print_section(f"{analytics.cohort.upper()} INTELLIGENCE")

        demand = analytics.demand
        compensation = analytics.compensation

        print("Confirmed postings:", demand.posting_count)
        print("Unique employers:", demand.unique_employers)
        print("Demand confidence:", confidence.demand.level)

        print(
            "Salary disclosure:",
            f"{compensation.disclosure_rate:.2f}%",
        )

        distribution = compensation.distribution

        if distribution is None:
            print("Salary benchmark: unavailable")
        else:
            print(
                "Median annual salary:",
                distribution.currency,
                f"{distribution.median:,.2f}",
            )

            print(
                "Middle 50%:",
                f"{distribution.first_quartile:,.2f}",
                "-",
                f"{distribution.third_quartile:,.2f}",
            )

        print(
            "Compensation confidence:",
            confidence.compensation.level,
        )

        print(
            "Skill extraction coverage:",
            f"{skills.extraction_coverage_percentage:.2f}%",
        )

        print(
            "Skill assessments:",
            f"{skills.completed_assessments}/{skills.total_postings}",
        )

        print(
            "Skills confidence:",
            confidence.skills.level,
        )

        print("\nTop verified skills:")

        for index, skill in enumerate(
            skills.frequencies[:10],
            start=1,
        ):
            level = confidence.skill_metrics[skill.canonical_name].level

            print(
                f"  {index}. {skill.canonical_name}: "
                f"{skill.posting_count}/"
                f"{skills.completed_assessments} postings "
                f"({skill.frequency_percentage:.2f}%) "
                f"[{level}]"
            )

        if not skills.frequencies:
            print("  No verified skill mentions available.")

    print_section("SKILL INFERENCE STATISTICS")

    print(
        json.dumps(
            intelligence.skill_inference_statistics,
            indent=2,
        )
    )


def handle_terminal_result(
    result: dict,
    thread_id: str,
    *,
    plan_only: bool = False,
    retrieval_only: bool = False,
) -> int:
    status = result.get("status")

    print(f"\nFinal status: {status}")

    if "search_plan" in result:
        print_section("VALIDATED SEARCH PLAN")
        print(result["search_plan"].model_dump_json(indent=2))

    # Preserve retrieval evidence even when a later
    # analytics node fails.
    retrieval_available = "search_plan" in result and bool(
        result.get("retrieval_statistics")
    )

    if not plan_only and retrieval_available:
        output_dir = export_retrieval_artifacts(
            result,
            thread_id,
        )

        print_section("RETRIEVAL ARTIFACTS")
        print(output_dir.resolve())

    if status in {"failed", "needs_input"}:
        for error in result.get("errors", []):
            print(f"[ERROR] {error}")

        print_run_notes(result)
        return 1

    if plan_only:
        if status != "ready" or "search_plan" not in result:
            print("[ERROR] Planning did not complete.")
            print_run_notes(result)
            return 1

        print_run_notes(result)
        print_section("PHASE 1 EXECUTION: SUCCESS")
        return 0

    if status not in {
        "retrieval_complete",
        "retrieval_limited",
    }:
        print("[ERROR] Unexpected retrieval terminal status.")
        print_run_notes(result)
        return 1

    if not retrieval_available:
        print("[ERROR] Retrieval statistics are missing.")
        return 1

    print_retrieval_results(result)
    print_run_notes(result)

    if status == "retrieval_limited":
        print_section("PHASE 2 EXECUTION: LIMITED EVIDENCE")
    else:
        print_section("PHASE 2 EXECUTION: SUCCESS")

    if retrieval_only:
        return 0

    analytics_status = result.get("analytics_status")

    if analytics_status not in {"complete", "limited"}:
        print("[ERROR] Analytics did not reach a terminal state.")
        return 1

    if not result.get("market_intelligence"):
        print("[ERROR] Market intelligence is missing.")
        return 1

    # Validate before reporting successful completion.
    MarketIntelligence.model_validate(result["market_intelligence"])

    # Persist before displaying the final intelligence.
    analytics_dir = export_intelligence_artifacts(
        result,
        thread_id,
    )

    print_market_intelligence(result)

    print_section("INTELLIGENCE ARTIFACTS")
    print(analytics_dir.resolve())

    print_section(f"PHASE 3 EXECUTION: {analytics_status.upper()}")

    return 0


def main() -> int:
    configure_logging()

    parser = argparse.ArgumentParser(
        description="TalentScout talent market research agent"
    )

    parser.add_argument(
        "request",
        nargs="?",
        help="Natural-language hiring request.",
    )

    modes = parser.add_mutually_exclusive_group()

    modes.add_argument(
        "--plan-only",
        action="store_true",
        help="Execute only hiring intake and search planning.",
    )

    modes.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Execute retrieval without market intelligence.",
    )

    args = parser.parse_args()

    print_section("TALENTSCOUT | TALENT MARKET RESEARCH AGENT")

    if args.plan_only:
        print("Phase 1 - Hiring Intake and Search Planning")
    elif args.retrieval_only:
        print("Phase 2 - Autonomous Jobs Retrieval")
    else:
        print("Phase 3 - Talent Market Intelligence")

    try:
        raw_request = (
            args.request if args.request is not None else input("\nHiring request: ")
        ).strip()

        if not raw_request:
            print("[ERROR] Hiring request cannot be empty.")
            return 2

        graph = build_graph(
            enable_retrieval=not args.plan_only,
            enable_analytics=(not args.plan_only and not args.retrieval_only),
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

        return handle_terminal_result(
            result,
            thread_id,
            plan_only=args.plan_only,
            retrieval_only=args.retrieval_only,
        )

    except (KeyboardInterrupt, EOFError):
        print("\nExecution cancelled.")
        return 130

    except Exception as exc:
        logging.getLogger(__name__).error(
            "CLI execution failed: %s",
            type(exc).__name__,
        )

        print(f"[ERROR] Execution failed: {type(exc).__name__}")

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
