"""Reproduce reporting from the persisted failed-run inputs."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

THREAD = "9be9f7a3-8e69-45f3-8c57-fb8387475f7c"

base = ROOT / "artifacts"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def build_state():
    retrieval = base / "retrieval" / THREAD
    analytics = base / "analytics" / THREAD

    state = {
        "raw_request": "Data Analyst in Bangalore",
        "raw_postings": load(retrieval / "raw_postings.json"),
        "relevant_postings": load(retrieval / "relevant_postings.json"),
        "occupational_postings": load(retrieval / "occupational_postings.json"),
        "relevance_decisions": load(retrieval / "relevance_decisions.json"),
        "market_intelligence": load(analytics / "market_intelligence.json"),
        "skill_assessments": load(analytics / "skill_assessments.json"),
        "search_plan": load(retrieval / "search_plan.json"),
        "search_attempts": load(retrieval / "search_attempts.json"),
        "assumptions": [],
        "retrieval_statistics": load(retrieval / "retrieval_statistics.json"),
        "relevance_inference_statistics": load(
            retrieval / "relevance_inference_statistics.json"
        ),
        "skill_inference_statistics": load(
            analytics / "skill_inference_statistics.json"
        ),
        "cohort_statistics": load(retrieval / "cohort_statistics.json"),
        "stage_timings": {},
    }

    return state


def main():
    from talent_scout.reporting.assembler import generate_hiring_brief

    state = build_state()

    print("raw_request:", state["raw_postings"] and len(state["raw_postings"]))

    try:
        result = generate_hiring_brief(state, THREAD)

        print("VERIFIED:", result["brief_status"], result["execution_status"])

        outlook = result["hiring_brief"]["hiring_outlook"]

        print("brief outlook:", json.dumps(outlook, indent=1)[:400])

    except Exception as exc:
        print("FAILED:", type(exc).__name__)

        print(str(exc)[:600])


main()
