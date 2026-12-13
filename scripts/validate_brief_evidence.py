from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from uuid import UUID

from talent_scout.evidence.catalog import build_evidence_catalog
from talent_scout.evidence.verification import (
    EvidenceVerificationError,
    build_verified_narrative,
    verify_catalog_integrity,
)
from talent_scout.processing.persistence import atomic_write_json
from talent_scout.reporting.synthesis import generate_brief_selection
from talent_scout.schemas.brief import (
    BriefSelection,
    EvidenceCatalog,
)
from talent_scout.schemas.intelligence import MarketIntelligence


def deterministic_validation_selection(
    catalog: EvidenceCatalog,
) -> BriefSelection:
    metrics = [metric for metric in catalog.metrics if metric.cohort == "exact_match"]

    def find(kind):
        for metric in metrics:
            if metric.kind == kind:
                return metric.evidence_id

        raise EvidenceVerificationError(f"Required metric missing: {kind}")

    count_id = find("posting_count")

    disclosure_id = find("salary_disclosure")

    salary_id = next(
        (
            metric.evidence_id
            for metric in metrics
            if metric.kind == "salary_distribution"
        ),
        None,
    )

    if salary_id is None:
        salary_id = find("salary_unavailable")

    skills = [
        metric.evidence_id for metric in metrics if metric.kind == "skill_frequency"
    ][:5]

    if not skills:
        skills = [find("skill_unavailable")]

    demand = [
        count_id,
        find("employer_count"),
        find("recent_postings"),
    ]

    return BriefSelection(
        summary_evidence_ids=[
            count_id,
            salary_id,
            skills[0],
        ],
        demand_evidence_ids=demand,
        compensation_evidence_ids=[
            disclosure_id,
            salary_id,
        ],
        skill_evidence_ids=skills,
    )


def print_narrative(narrative):
    print("\nEXECUTIVE SUMMARY")
    print("=" * 64)

    for statement in narrative.executive_summary:
        print(statement)

    groups = (
        ("DEMAND", narrative.demand_insights),
        ("COMPENSATION", narrative.compensation_insights),
        ("SKILLS", narrative.skill_insights),
    )

    for title, insights in groups:
        print(f"\n{title}")
        print("=" * 64)

        for insight in insights:
            print(f"- {insight.statement}")

            print(
                f"  Confidence: {insight.confidence} | "
                f"Supporting postings: "
                f"{insight.supporting_posting_count}"
            )

            print(f"  Evidence: {insight.evidence_id}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate hiring brief evidence using stored real market intelligence."
        )
    )

    parser.add_argument("thread_id", type=UUID)

    parser.add_argument(
        "--live-synthesis",
        action="store_true",
        help="Perform real structured LLM evidence selection.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    logging.getLogger("httpx").setLevel(logging.WARNING)

    thread_id = str(args.thread_id)

    source = Path("artifacts") / "analytics" / thread_id / "market_intelligence.json"

    if not source.is_file():
        parser.error("Market intelligence artifact not found.")

    try:
        intelligence = MarketIntelligence.model_validate_json(
            source.read_text(encoding="utf-8")
        )

        catalog = build_evidence_catalog(intelligence)

        verify_catalog_integrity(
            catalog,
            intelligence,
        )

        print("\nEVIDENCE CATALOG VALIDATED")
        print("=" * 64)
        print(f"Source thread: {thread_id}")
        print(f"Total metrics: {len(catalog.metrics)}")
        print(f"Exact-match postings: {catalog.exact_match_count}")
        print(f"Occupational postings: {catalog.occupational_count}")

        if args.live_synthesis:
            from talent_scout.config import get_settings
            from talent_scout.providers.llm import create_llm

            llm = create_llm(get_settings())

            selection = generate_brief_selection(
                catalog,
                llm,
            )

            method = "llm_verified"
            logical_calls = 1

        else:
            selection = deterministic_validation_selection(catalog)

            method = "deterministic_fallback"
            logical_calls = 0

        narrative = build_verified_narrative(
            selection,
            catalog,
            intelligence,
            synthesis_method=method,
        )

        output_dir = Path("artifacts") / "brief_validation" / thread_id / method

        files = {
            "evidence_catalog.json": catalog.model_dump(mode="json"),
            "brief_selection.json": selection.model_dump(mode="json"),
            "verified_narrative.json": narrative.model_dump(mode="json"),
            "verification_report.json": {
                "source_thread_id": thread_id,
                "catalog_verified": True,
                "selection_verified": True,
                "narrative_verified": True,
                "synthesis_method": method,
                "new_adzuna_calls": 0,
                "logical_synthesis_invocations": logical_calls,
                "final_hiring_brief_generated": False,
            },
        }

        for filename, content in files.items():
            atomic_write_json(
                output_dir / filename,
                content,
            )

        print_narrative(narrative)

        print("\nVERIFICATION REPORT")
        print("=" * 64)

        print(
            json.dumps(
                files["verification_report.json"],
                indent=2,
            )
        )

        print(f"\nArtifacts: {output_dir.resolve()}")
        print("PHASE 4A-4C VALIDATION: PASSED")

        return 0

    except Exception as exc:
        logging.getLogger(__name__).error(
            "Brief validation failed: %s",
            type(exc).__name__,
        )

        # Avoid logging raw provider responses or secrets.
        if isinstance(exc, EvidenceVerificationError):
            print(str(exc))

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
