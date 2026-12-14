"""Skill assessment artifact persistence regressions.

The terminal Streamlit result must carry completed skill assessments
so the analytics export persists them under the actual thread ID,
matching the CLI export footprint. An empty assessment list must
remain a legitimate export when no assessments exist.
"""

import json
from datetime import UTC, datetime

from talent_scout.analytics.aggregation import analyze_market
from talent_scout.analytics.export import export_intelligence_artifacts
from talent_scout.analytics.intelligence import build_market_intelligence
from talent_scout.schemas.analytics import AnalyticsContext
from talent_scout.ui.events import EventQueue
from talent_scout.ui.worker import ResearchWorker

THREAD_ID = "9be9f7a3-8e69-45f3-8c57-fb8387475f7c"

REFERENCE_TIME = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)


def empty_intelligence():
    context = AnalyticsContext.model_validate(
        {
            "role": "Data Analyst",
            "location": "Bangalore",
            "country_code": "in",
            "requested_currency": "USD",
            "lookback_days": 30,
            "reference_time": REFERENCE_TIME,
            "coverage": "empty",
            "retained_postings": 0,
            "completed_assessments": 0,
            "failed_assessments": 0,
            "pending_assessments": 0,
        }
    )

    market = analyze_market(
        exact_postings=[],
        occupational_postings=[],
        context=context,
    )

    return build_market_intelligence(
        market,
        assessments=[],
        minimum_postings=5,
        has_mandatory_constraints=True,
    )


def make_worker():
    return ResearchWorker(
        graph_factory=lambda: None,
        request="Data Analyst in Bangalore",
        thread_id=THREAD_ID,
        events=EventQueue(),
    )


def test_terminal_result_preserves_skill_assessments():
    worker = make_worker()

    worker._consume(
        {
            "extract_skills": {
                "skill_assessments": [
                    {
                        "posting_id": "adzuna:in:1",
                        "execution_status": "completed",
                    }
                ],
            }
        }
    )

    worker._emit_terminal()

    assert worker.result is not None

    assert worker.result.get("skill_assessments") == [
        {
            "posting_id": "adzuna:in:1",
            "execution_status": "completed",
        }
    ]


def test_analytics_export_persists_completed_assessments(tmp_path):
    worker = make_worker()

    worker._consume(
        {
            "analyze_market": {
                "market_intelligence": empty_intelligence().model_dump(mode="json"),
            }
        }
    )

    worker.state["skill_assessments"] = [
        {
            "posting_id": "adzuna:in:1",
            "execution_status": "completed",
        }
    ]

    worker._emit_terminal()

    from talent_scout.ui import session as session_module

    session = session_module.UISession()

    session.thread_id = THREAD_ID

    export_intelligence_artifacts(
        worker.result,
        THREAD_ID,
        root=tmp_path,
    )

    persisted = json.loads(
        (tmp_path / "analytics" / THREAD_ID / "skill_assessments.json").read_text(
            encoding="utf-8"
        )
    )

    assert len(persisted) == 1

    assert persisted[0]["posting_id"] == "adzuna:in:1"
