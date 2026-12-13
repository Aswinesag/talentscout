"""Reproduction probe: outlook verification mismatch under degradation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "unit"))

from datetime import datetime, UTC

from talent_scout.analytics.intelligence import build_market_intelligence
from talent_scout.analytics.aggregation import analyze_market
from talent_scout.evidence.catalog import build_evidence_catalog
from talent_scout.reporting.assembler import (
    build_outlook,
    build_recommendations,
    build_run_notes,
    generate_hiring_brief,
)
from talent_scout.reporting.synthesis import synthesize_narrative
from talent_scout.schemas.brief import HiringBrief

from test_zero_match_reporting import (
    THREAD_ID,
    build_context,
    build_state,
    completed_skill,
)


def make_posting_factory(reference_time):
    from datetime import timedelta

    from talent_scout.schemas.posting import JobPosting

    def factory(identifier="1", **overrides):
        values = {
            "posting_id": f"adzuna:us:{identifier}",
            "source_id": str(identifier),
            "title": "Software Engineer",
            "company": "Example Employer",
            "location": "Texas",
            "country_code": "us",
            "description": "Software development using Python and SQL.",
            "contract_time": "full_time",
            "salary_min": 60000.0,
            "salary_max": 80000.0,
            "salary_currency": "USD",
            "salary_period": "annual",
            "salary_is_predicted": False,
            "created_at": reference_time - timedelta(days=2),
            "retrieved_at": reference_time,
            "search_title": "Software Engineer",
            "search_attempt": 0,
        }

        values.update(overrides)

        return JobPosting.model_validate(values)

    return factory


def main():
    reference_time = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)

    # Scenario mirroring the live run: provider cooldowns left
    # relevance assessments pending; skills partially complete.
    # 25 occupational postings retained, 20 completed, 5 pending.
    make_posting = make_posting_factory(reference_time)

    occupational = [make_posting(str(i)) for i in range(20)]

    context = build_context(
        reference_time,
        completed=20,
        pending=5,
        retained=25,
        coverage="incomplete",
    )

    market = analyze_market(
        exact_postings=occupational[:20],
        occupational_postings=occupational,
        context=context,
    )

    skills = [completed_skill(make_posting, i) for i in range(15)]

    intelligence = build_market_intelligence(
        market,
        assessments=skills,
        minimum_postings=5,
        has_mandatory_constraints=True,
    )

    try:
        result = generate_hiring_brief(
            build_state(intelligence, occupational=occupational, skills=skills),
            THREAD_ID,
        )

        print("VERIFIED", result["brief_status"], result["execution_status"])

        return

    except Exception as exc:
        print("FAILED:", type(exc).__name__, str(exc)[:200])

    # Manual pipeline steps with field-by-field diff.
    catalog = build_evidence_catalog(intelligence)

    synthesis = synthesize_narrative(catalog, intelligence, llm=None)

    recommendations = build_recommendations(catalog, synthesis.narrative)

    from talent_scout.reporting.assembler import execution_limitations

    limitations = list(dict.fromkeys(catalog.limitations + intelligence.limitations))

    if synthesis.statistics["fallback_used"]:
        limitations.append(
            "The narrative used verified deterministic "
            "selection rather than successful LLM synthesis."
        )

    limitations.extend(execution_limitations(intelligence))

    brief = HiringBrief(
        role=catalog.role,
        location=catalog.location,
        country_code=catalog.country_code,
        generated_at=datetime.now(UTC),
        narrative=synthesis.narrative,
        recommendations=recommendations,
        hiring_outlook=build_outlook(intelligence),
        run_notes=build_run_notes(
            build_state(intelligence, occupational=occupational, skills=skills),
            intelligence,
            THREAD_ID,
        ),
        limitations=limitations,
    )

    expected = build_outlook(intelligence)

    print("brief outlook :", brief.hiring_outlook)
    print("expected      :", expected)
    print("EQUAL:", brief.hiring_outlook == expected)

    if brief.hiring_outlook != expected:
        b = brief.hiring_outlook.model_dump()
        e = expected.model_dump()

        for key in b:
            if b[key] != e[key]:
                print(f"DIFF {key}: brief={b[key]!r} expected={e[key]!r}")


main()
