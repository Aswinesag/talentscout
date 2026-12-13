import argparse
import json
import logging
from pathlib import Path
from uuid import UUID, uuid4

from langgraph.types import Command

from talent_scout.analytics.export import (
    export_intelligence_artifacts,
)
from talent_scout.config import get_settings
from talent_scout.graph.builder import build_graph
from talent_scout.processing.persistence import atomic_write_json
from talent_scout.processing.recovery import (
    RecoveryIdentityError,
    canonical_thread_id,
    execution_metadata_path,
    read_execution_metadata,
)
from talent_scout.reporting.export import export_brief_artifacts
from talent_scout.reporting.markdown import render_markdown
from talent_scout.schemas.brief import HiringBrief
from talent_scout.schemas.intelligence import (
    MarketIntelligence,
)


def as_json(value):
    return value.model_dump(mode="json") if hasattr(value, "model_dump") else value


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
            as_json(entry)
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
                "relevance_inference_statistics", result.get("inference_statistics", {})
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
    root: Path = Path("artifacts"),
) -> Path:
    thread_id = str(UUID(thread_id))
    output_dir = Path(root) / "retrieval" / thread_id

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    files = {
        "search_plan.json": (as_json(result["search_plan"])),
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
            "analytics_status": result.get("analytics_status"),
            "clarification_rounds": result.get("clarification_rounds", 0),
            "errors": result.get("errors", []),
            "active_lookback_days": result.get("active_lookback_days"),
            "clarifications": [
                as_json(entry)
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


def print_hiring_brief(result: dict) -> None:
    brief = HiringBrief.model_validate(result["hiring_brief"])
    print_section("VERIFIED HIRING BRIEF")
    print(render_markdown(brief))
    print_section("BRIEF SYNTHESIS STATISTICS")
    print(json.dumps(result["synthesis_statistics"], indent=2, ensure_ascii=False))


def handle_terminal_result(
    result: dict,
    thread_id: str,
    *,
    plan_only: bool = False,
    retrieval_only: bool = False,
    analytics_only: bool = False,
    require_brief: bool = False,
) -> int:
    if sum((plan_only, retrieval_only, analytics_only)) > 1:
        raise ValueError("Execution modes are mutually exclusive.")

    status = result.get("status")
    print(f"\nFinal status: {status}")
    if result.get("search_plan") is not None:
        print_section("VALIDATED SEARCH PLAN")
        print(json.dumps(as_json(result["search_plan"]), indent=2, ensure_ascii=False))

    retrieval_available = result.get("search_plan") is not None and bool(
        result.get("retrieval_statistics")
    )
    if not plan_only and retrieval_available:
        output_dir = export_retrieval_artifacts(result, thread_id)
        print_section("RETRIEVAL ARTIFACTS")
        print(output_dir.resolve())

    analytics_available = (
        not plan_only
        and not retrieval_only
        and status != "needs_input"
        and retrieval_available
        and result.get("analytics_status") in {"complete", "limited"}
        and bool(result.get("market_intelligence"))
    )
    if analytics_available:
        MarketIntelligence.model_validate(result["market_intelligence"])
        analytics_dir = export_intelligence_artifacts(result, thread_id)
        print_section("INTELLIGENCE ARTIFACTS")
        print(analytics_dir.resolve())

    if status in {"failed", "needs_input"}:
        for error in result.get("errors", []):
            print(f"[ERROR] {error}")
        print_run_notes(result)
        return 1

    if plan_only:
        if status != "ready" or result.get("search_plan") is None:
            print("[ERROR] Expected validated search plan.")
            return 1
        print_run_notes(result)
        print_section("PHASE 1 EXECUTION: SUCCESS")
        return 0

    if (
        status not in {"retrieval_complete", "retrieval_limited"}
        or not retrieval_available
    ):
        print("[ERROR] Expected completed retrieval statistics.")
        return 1

    print_retrieval_results(result)
    print_run_notes(result)
    print_section(
        "PHASE 2 EXECUTION: "
        + ("LIMITED EVIDENCE" if status == "retrieval_limited" else "SUCCESS")
    )
    if retrieval_only:
        return 0

    if not analytics_available:
        print("[ERROR] Expected completed market intelligence.")
        return 1
    print_market_intelligence(result)
    print_section("PHASE 3 EXECUTION: " + result["analytics_status"].upper())

    if analytics_only:
        return 0
    if not result.get("hiring_brief"):
        if require_brief:
            print("[ERROR] Expected hiring brief was not generated.")
            return 1
        # Compatibility with existing Phase 3 terminal-flow replay callers.
        return 0
    if result.get("brief_status") != "verified":
        print("[ERROR] Hiring brief has not been verified.")
        print("BRIEF NOT VERIFIED: EXECUTION FAILED")
        return 1
    HiringBrief.model_validate(result["hiring_brief"])
    brief_dir = export_brief_artifacts(result, thread_id)
    print_hiring_brief(result)
    print_section("HIRING BRIEF ARTIFACTS")
    print(brief_dir.resolve())
    print_section("PHASE 4 EXECUTION: VERIFIED")
    print("BRIEF VERIFIED")
    execution_status = result.get("execution_status")
    if execution_status == "complete":
        print("EXECUTION COMPLETE")
    elif execution_status == "limited":
        print(
            "EXECUTION LIMITED: assessment coverage was incomplete "
            "or provider degradation occurred; see brief limitations."
        )
    elif execution_status == "failed":
        print("EXECUTION FAILED")
    else:
        print("EXECUTION STATUS: not recorded for this execution.")
    return 0


def run_recovery(args) -> int:
    """Resume an interrupted execution on its original thread.

    Durable assessment checkpoints under the thread's checkpoint
    directory are restored by the recovery-enabled nodes; the
    canonical thread ID is reused so no completed provider work
    is restarted. Phase 1 state is seeded from execution
    metadata when available.
    """

    settings = get_settings()

    try:
        thread_id = canonical_thread_id(args.resume)
    except RecoveryIdentityError as exc:
        print(f"[ERROR] {exc}")
        return 2

    metadata = read_execution_metadata(
        execution_metadata_path(
            settings.checkpoint_root,
            thread_id,
        )
    )

    raw_request = (args.request or "").strip()

    if metadata is not None:
        raw_request = str(metadata.get("raw_request") or raw_request).strip()
    elif not raw_request:
        print(
            "[ERROR] No execution metadata found for thread "
            f"{thread_id}. Supply the original hiring request as a "
            "positional argument to restart Phase 1 explicitly."
        )
        return 2

    if metadata is None:
        print(
            "[WARNING] No execution metadata found for thread "
            f"{thread_id}; Phase 1 will be re-executed."
        )

    if not raw_request:
        print("[ERROR] Hiring request cannot be empty.")
        return 2

    recovery_settings = settings.model_copy(
        update={"enable_durable_recovery": True},
    )

    graph = build_graph(
        settings=recovery_settings,
        enable_retrieval=True,
        enable_analytics=True,
        enable_brief=True,
    )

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

    if metadata is not None:
        if metadata.get("hiring_request"):
            initial_state["hiring_request"] = metadata["hiring_request"]

        if metadata.get("search_plan"):
            initial_state["search_plan"] = metadata["search_plan"]

    print(f"\nResuming thread ID: {thread_id}")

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
        require_brief=True,
    )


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

    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--plan-only",
        action="store_true",
        help="Execute only Phase 1 hiring intake.",
    )

    modes.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Skip Phase 3 market intelligence.",
    )

    modes.add_argument(
        "--analytics-only",
        action="store_true",
        help="Skip final hiring brief generation.",
    )

    modes.add_argument(
        "--resume",
        metavar="THREAD_ID",
        help=(
            "Resume assessment-level recovery using the original "
            "thread ID. Compatible completed assessments are restored "
            "from durable checkpoints. Retrieval or incompatible "
            "assessments may require re-execution."
        ),
    )
    args = parser.parse_args()

    print_section("TALENTSCOUT | TALENT MARKET RESEARCH AGENT")

    print(
        "Phase 1 - Hiring Intake and Search Planning"
        if args.plan_only
        else "Phase 2 - Autonomous Jobs Retrieval"
        if args.retrieval_only
        else "Phase 3 - Talent Market Intelligence"
        if args.analytics_only
        else "Phase 4 - Verified Hiring Brief"
    )

    if args.resume:
        try:
            return run_recovery(args)
        except (KeyboardInterrupt, EOFError):
            print("\nExecution cancelled.")
            return 130
        except Exception as exc:
            print(f"[ERROR] Execution failed: {type(exc).__name__}")
            return 1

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
            enable_brief=not (
                args.plan_only or args.retrieval_only or args.analytics_only
            ),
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
            analytics_only=args.analytics_only,
            require_brief=not (
                args.plan_only or args.retrieval_only or args.analytics_only
            ),
        )

    except (KeyboardInterrupt, EOFError):
        print("\nExecution cancelled.")
        return 130

    except Exception as exc:
        print(f"[ERROR] Execution failed: {type(exc).__name__}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
