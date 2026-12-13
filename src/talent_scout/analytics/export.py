from __future__ import annotations

from pathlib import Path
from uuid import UUID

from talent_scout.processing.persistence import atomic_write_json
from talent_scout.schemas.intelligence import MarketIntelligence
from talent_scout.schemas.skills import PostingSkillAssessment


def export_intelligence_artifacts(
    result: dict,
    thread_id: str,
    root: Path = Path("artifacts"),
) -> Path:
    thread_id = str(UUID(thread_id))

    intelligence = MarketIntelligence.model_validate(result["market_intelligence"])

    assessments = [
        PostingSkillAssessment.model_validate(record)
        for record in result.get("skill_assessments", [])
    ]

    output = root / "analytics" / thread_id

    files = {
        "market_analytics.json": (intelligence.market.model_dump(mode="json")),
        "market_intelligence.json": (intelligence.model_dump(mode="json")),
        "demand_analytics.json": {
            "exact_match": (
                intelligence.market.exact_match.demand.model_dump(mode="json")
            ),
            "occupational": (
                intelligence.market.occupational.demand.model_dump(mode="json")
            ),
        },
        "compensation_analytics.json": {
            "exact_match": (
                intelligence.market.exact_match.compensation.model_dump(mode="json")
            ),
            "occupational": (
                intelligence.market.occupational.compensation.model_dump(mode="json")
            ),
        },
        "skill_assessments.json": [
            assessment.model_dump(mode="json") for assessment in assessments
        ],
        "skills_analytics.json": {
            "exact_match": (intelligence.exact_match_skills.model_dump(mode="json")),
            "occupational": (intelligence.occupational_skills.model_dump(mode="json")),
        },
        "confidence.json": {
            "exact_match": (
                intelligence.exact_match_confidence.model_dump(mode="json")
            ),
            "occupational": (
                intelligence.occupational_confidence.model_dump(mode="json")
            ),
        },
        "hiring_outlook.json": (intelligence.outlook.model_dump(mode="json")),
        "skill_inference_statistics.json": (intelligence.skill_inference_statistics),
    }

    for filename, content in files.items():
        atomic_write_json(
            output / filename,
            content,
        )

    atomic_write_json(
        output / "manifest.json",
        {
            "thread_id": thread_id,
            "schema_version": intelligence.schema_version,
            "analytics_status": result.get("analytics_status"),
            "files": sorted(files),
        },
    )

    return output
