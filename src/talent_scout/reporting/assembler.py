from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from talent_scout.evidence.catalog import build_evidence_catalog
from talent_scout.reporting.recommendations import (
    build_recommendations,
)
from talent_scout.reporting.synthesis import (
    synthesize_narrative,
)
from talent_scout.schemas.brief import (
    BriefClarification,
    BriefOutlook,
    BriefRunNotes,
    HiringBrief,
)
from talent_scout.schemas.intelligence import MarketIntelligence


def as_dict(value) -> dict:
    if isinstance(value, dict):
        return value

    return value.model_dump(mode="json")


def build_run_notes(
    state: dict,
    intelligence: MarketIntelligence,
    thread_id: str,
) -> BriefRunNotes:
    thread_id = str(UUID(thread_id))

    context = intelligence.market.context
    stats = as_dict(state["retrieval_statistics"])

    clarifications = []

    for item in state.get("clarification_history", []):
        entry = as_dict(item)

        for question, answer in zip(
            entry["questions"],
            entry["answers"],
            strict=True,
        ):
            clarifications.append(
                BriefClarification(
                    question=question,
                    answer=answer,
                )
            )

    attempts = [as_dict(item) for item in state.get("search_attempts", [])]

    broadening_attempts = state.get("broadening_attempts")

    if broadening_attempts is None:
        # Derive the number of broadened search windows
        # from the recorded retrieval history.
        plan = as_dict(state["search_plan"])

        windows = {
            attempt["lookback_days"]
            for attempt in attempts
            if attempt.get("lookback_days") is not None
            and attempt["lookback_days"] > plan["lookback_days"]
        }

        broadening_attempts = len(windows)

    raw_count = stats.get("raw_postings_received")

    if raw_count is None:
        raise ValueError("Raw provider posting count is unavailable.")

    return BriefRunNotes(
        thread_id=thread_id,
        original_request=state["raw_request"],
        clarifications=clarifications,
        assumptions=list(state.get("assumptions", [])),
        warnings=list(
            dict.fromkeys(
                context.retrieval_warnings + state.get("retrieval_warnings", [])
            )
        ),
        raw_postings_received=raw_count,
        retained_postings=context.retained_postings,
        relevant_postings=(intelligence.market.exact_match.demand.posting_count),
        occupational_postings=(intelligence.market.occupational.demand.posting_count),
        completed_assessments=context.completed_assessments,
        failed_assessments=context.failed_assessments,
        pending_assessments=context.pending_assessments,
        broadening_attempts=broadening_attempts,
        lookback_days=context.lookback_days,
        coverage=context.coverage,
    )


def build_outlook(
    intelligence: MarketIntelligence,
) -> BriefOutlook:
    outlook = intelligence.outlook

    return BriefOutlook(
        classification=outlook.outlook,
        reason=outlook.reason,
        confidence=outlook.confidence,
        supporting_posting_count=outlook.supporting_postings,
        methodology=outlook.methodology,
    )


def generate_hiring_brief(
    state: dict,
    thread_id: str,
    llm=None,
    controller=None,
) -> dict:
    intelligence = MarketIntelligence.model_validate(state["market_intelligence"])

    catalog = build_evidence_catalog(intelligence)

    synthesis = synthesize_narrative(
        catalog,
        intelligence,
        llm=llm,
        controller=controller,
    )

    recommendations = build_recommendations(
        catalog,
        synthesis.narrative,
    )

    limitations = list(dict.fromkeys(catalog.limitations + intelligence.limitations))

    if synthesis.statistics["fallback_used"]:
        limitations.append(
            "The narrative used verified deterministic "
            "selection rather than successful LLM synthesis."
        )

    brief = HiringBrief(
        role=catalog.role,
        location=catalog.location,
        country_code=catalog.country_code,
        generated_at=datetime.now(UTC),
        narrative=synthesis.narrative,
        recommendations=recommendations,
        hiring_outlook=build_outlook(intelligence),
        run_notes=build_run_notes(
            state,
            intelligence,
            thread_id,
        ),
        limitations=limitations,
    )

    # Import locally to avoid an import cycle.
    from talent_scout.reporting.verification import (
        verify_hiring_brief,
    )

    verification = verify_hiring_brief(
        brief,
        catalog,
        intelligence,
        state,
    )

    return {
        "hiring_brief": brief.model_dump(mode="json"),
        "evidence_catalog": catalog.model_dump(mode="json"),
        "brief_selection": synthesis.selection.model_dump(mode="json"),
        "synthesis_statistics": synthesis.statistics,
        "brief_verification": verification,
        "brief_status": "verified",
    }
