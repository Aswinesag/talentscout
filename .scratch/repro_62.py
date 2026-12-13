"""Reproduce the Phase 6.2 EvidenceVerificationError."""
from datetime import UTC, datetime, timedelta

from talent_scout.analytics.aggregation import analyze_market
from talent_scout.analytics.intelligence import build_market_intelligence
from talent_scout.evidence.catalog import build_evidence_catalog
from talent_scout.reporting.selection import deterministic_selection
from talent_scout.schemas.analytics import AnalyticsContext
from talent_scout.schemas.posting import JobPosting

REF = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)

def posting(identifier, company="Example Employer"):
    return JobPosting.model_validate({
        "posting_id": f"adzuna:us:{identifier}",
        "source_id": str(identifier),
        "title": "Software Engineer",
        "company": company,
        "location": "Texas",
        "country_code": "us",
        "description": "Software development using Python and SQL.",
        "contract_time": "full_time",
        "salary_min": 60000.0,
        "salary_max": 80000.0,
        "salary_currency": "USD",
        "salary_period": "annual",
        "salary_is_predicted": False,
        "created_at": REF - timedelta(days=2),
        "retrieved_at": REF,
        "search_title": "Software Engineer",
        "search_attempt": 0,
    })

# Case matching the failure report: 20 assessed postings, 0 confirmed
# exact matches. The occupational cohort gets the 20 postings.
import os
EMPTY_BOTH = os.environ.get("EMPTY_BOTH") == "1"
occupational = [] if EMPTY_BOTH else [posting(i, f"Employer {i}") for i in range(20)]

context = AnalyticsContext.model_validate({
    "role": "Software Engineer",
    "location": "Texas",
    "country_code": "us",
    "requested_currency": "USD",
    "lookback_days": 30,
    "reference_time": REF,
    "coverage": "empty" if EMPTY_BOTH else "limited",
    "retained_postings": 20,
    "completed_assessments": 20,
    "failed_assessments": 0,
    "pending_assessments": 0,
})

market = analyze_market(
    exact_postings=[],
    occupational_postings=occupational,
    context=context,
)

try:
    intelligence = build_market_intelligence(
        market,
        assessments=[],
        minimum_postings=50,
        has_mandatory_constraints=True,
    )
    print("intelligence built")
except Exception as exc:
    print("INTELLIGENCE FAIL:", type(exc).__name__, exc)
    raise SystemExit(1)

try:
    catalog = build_evidence_catalog(intelligence)
    print("catalog built, metrics:", len(catalog.metrics))
except Exception as exc:
    print("CATALOG FAIL:", type(exc).__name__, exc)
    raise SystemExit(1)

try:
    selection = deterministic_selection(catalog)
    print("selection ok")
except Exception as exc:
    print("SELECTION FAIL:", type(exc).__name__, exc)
    raise SystemExit(1)

# Now the full brief generation path
state = {
    "raw_request": "Software Engineer in Texas",
    "raw_postings": [],
    "relevant_postings": [],
    "occupational_postings": occupational,
    "relevance_decisions": [],
    "market_intelligence": intelligence.model_dump(mode="json"),
    "skill_assessments": [],
    "search_plan": {"lookback_days": 30},
    "search_attempts": [],
    "assumptions": [],
    "retrieval_statistics": {"raw_postings_received": 50},
    "relevance_inference_statistics": {},
    "skill_inference_statistics": {},
    "stage_timings": {},
    "cohort_statistics": {},
}

from talent_scout.reporting.assembler import generate_hiring_brief
try:
    result = generate_hiring_brief(state, "5cd4a3aa-2f36-4a8a-9be7-9d5f89f3f9d3", llm=None)
    print("brief generated, status:", result.get("brief_status"), "exec:", result.get("execution_status"))
except Exception as exc:
    print("BRIEF FAIL:", type(exc).__name__, str(exc)[:300])
