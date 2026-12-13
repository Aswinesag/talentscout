"""Phase 6.2: variant matrix for the zero-match EvidenceVerificationError."""
from datetime import UTC, datetime, timedelta

from talent_scout.analytics.aggregation import analyze_market
from talent_scout.analytics.intelligence import build_market_intelligence
from talent_scout.reporting.assembler import generate_hiring_brief
from talent_scout.schemas.analytics import AnalyticsContext
from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.skills import PostingSkillAssessment

REF = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)


def posting(identifier, company="Example Employer"):
    return JobPosting.model_validate({
        "posting_id": f"adzuna:us:{identifier}",
        "source_id": str(identifier),
        "title": "Data Analyst",
        "company": company,
        "location": "Bangalore",
        "country_code": "in",
        "description": "Data analysis using Python and SQL dashboards.",
        "contract_time": "full_time",
        "salary_min": 60000.0,
        "salary_max": 80000.0,
        "salary_currency": "USD",
        "salary_period": "annual",
        "salary_is_predicted": False,
        "created_at": REF - timedelta(days=2),
        "retrieved_at": REF,
        "search_title": "Data Analyst",
        "search_attempt": 0,
    })


def skill_assessment(identifier, verdict="completed"):
    return PostingSkillAssessment.model_validate({
        "posting_id": f"adzuna:us:{identifier}",
        "execution_status": verdict,
        "skills": [
            {
                "canonical_name": "python",
                "original_name": "Python",
                "category": "technical",
                "requirement_level": "required",
                "evidence": "Python",
            }
        ]
        if verdict == "completed"
        else [],
    })


def build(variant):
    occupational = (
        []
        if variant["occupational"] == "empty"
        else [posting(i, f"Employer {i}") for i in range(20)]
    )
    completed = variant.get("completed", 20)
    failed = variant.get("failed", 0)
    pending = variant.get("pending", 0)

    context = AnalyticsContext.model_validate({
        "role": "Data Analyst",
        "location": "Bangalore",
        "country_code": "in",
        "requested_currency": "USD",
        "lookback_days": 30,
        "reference_time": REF,
        "coverage": variant["coverage"],
        "retained_postings": 20,
        "completed_assessments": completed,
        "failed_assessments": failed,
        "pending_assessments": pending,
    })

    market = analyze_market(
        exact_postings=[],
        occupational_postings=occupational,
        context=context,
    )

    assessments = (
        [skill_assessment(i) for i in range(20)]
        if variant.get("skills") == "completed"
        else []
    )

    intelligence = build_market_intelligence(
        market,
        assessments=assessments,
        minimum_postings=5,
        has_mandatory_constraints=True,
    )

    skills_total = len(occupational)
    state = {
        "raw_request": "Data Analyst in Bangalore",
        "raw_postings": [p.model_dump(mode="json") for p in occupational],
        "relevant_postings": [],
        "occupational_postings": [p.model_dump(mode="json") for p in occupational],
        "relevance_decisions": [],
        "market_intelligence": intelligence.model_dump(mode="json"),
        "skill_assessments": [a.model_dump(mode="json") for a in assessments],
        "search_plan": {"lookback_days": 30},
        "search_attempts": [
            {
                "attempt": 0,
                "title": "Data Analyst",
                "location": "Bangalore",
                "country_code": "in",
                "page": 1,
                "lookback_days": 30,
                "provider_count": 199,
                "received_count": 50,
                "normalized_count": 50,
                "new_unique_count": 20,
                "status": "success",
                "error": None,
            }
        ],
        "assumptions": ["Bangalore is inferred to be in India."],
        "retrieval_statistics": {
            "raw_postings_received": 50,
            "tool_calls": 1,
            "successful_searches": 1,
            "failed_searches": 0,
            "normalized_postings": 50,
            "duplicates_removed": 0,
            "unique_postings": 20,
            "relevant_postings": 0,
            "irrelevant_postings": 2,
            "uncertain_postings": 18 - failed - pending,
            "completed_assessments": completed,
            "failed_assessments": failed,
            "pending_assessments": pending,
            "broadening_attempts": 0,
            "coverage": variant["coverage"],
        },
        "relevance_inference_statistics": {},
        "skill_inference_statistics": {},
        "retrieval_warnings": [],
        "stage_timings": {},
        "clarification_history": [],
    }
    return state, skills_total


VARIANTS = {
    "A_empty_both": {"occupational": "empty", "coverage": "empty"},
    "B_two_failed": {
        "occupational": "empty",
        "coverage": "incomplete",
        "completed": 18,
        "failed": 2,
    },
    "C_two_pending": {
        "occupational": "empty",
        "coverage": "incomplete",
        "completed": 18,
        "pending": 2,
    },
    "D_occupational_no_skills": {"occupational": "full", "coverage": "limited"},
    "E_occupational_skills_done": {
        "occupational": "full",
        "coverage": "limited",
        "skills": "completed",
    },
}

for name, variant in VARIANTS.items():
    state, skills_total = build(variant)
    try:
        result = generate_hiring_brief(state, "9be9f7a3-8e69-45f3-8c57-fb8387475f7c")
        print(
            name,
            "OK status=%s verified=%s" % (
                result["execution_status"],
                result["brief_status"],
            ),
        )
    except Exception as exc:
        print(name, "FAIL:", type(exc).__name__, str(exc)[:200])

# --- LLM path variants -------------------------------------------------
class ScriptedModel:
    def __init__(self, results):
        self.results = iter(results)

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages):
        result = next(self.results)
        if isinstance(result, Exception):
            raise result
        return result


def llm_case(name, results):
    state, _ = build(VARIANTS["A_empty_both"])
    try:
        result = generate_hiring_brief(
            state,
            "9be9f7a3-8e69-45f3-8c57-fb8387475f7c",
            llm=ScriptedModel(results),
        )
        print(name, "OK", result["brief_verification"]["synthesis_method"])
    except Exception as exc:
        print(name, "FAIL:", type(exc).__name__, str(exc)[:160])


from talent_scout.reporting.selection import DiscretionarySelection

# Bad LLM: unknown evidence ids -> semantic rejection -> fallback
llm_case("F_llm_bad_ids", [
    DiscretionarySelection(demand_evidence_ids=["bogus.id"], skill_evidence_ids=[])
    .model_dump(mode="json"),
    DiscretionarySelection(demand_evidence_ids=["bogus.id"], skill_evidence_ids=[])
    .model_dump(mode="json"),
])

# Bad LLM: schema-invalid payloads
llm_case("G_llm_garbage", ["not a dict", {"demand_evidence_ids": 5}])

# Good LLM: valid discretionary selection
llm_case("H_llm_good", [
    DiscretionarySelection(demand_evidence_ids=[], skill_evidence_ids=[]).model_dump(
        mode="json"
    )
])

# Raw-response envelope shape (include_raw=True)
llm_case("I_llm_raw_envelope", [
    {
        "raw": None,
        "parsed": None,
        "parsing_error": "bad json",
    },
    DiscretionarySelection(demand_evidence_ids=[], skill_evidence_ids=[]).model_dump(
        mode="json"
    ),
])
