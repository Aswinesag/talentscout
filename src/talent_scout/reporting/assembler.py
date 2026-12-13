from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from talent_scout.analytics.outlook import OutlookAssessment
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


def outlook_to_brief(outlook: OutlookAssessment) -> BriefOutlook:
    """Canonical conversion from the trusted analytics outlook.

    This is the single authoritative mapping between the
    analytics outlook schema and the brief outlook schema. Both
    report assembly and evidence verification MUST derive the
    brief outlook through this function so the two sides can
    never use different representations of the same trusted
    analytics object. No LLM synthesis or presentation layer may
    modify the outlook.
    """

    return BriefOutlook(
        classification=outlook.outlook,
        reason=outlook.reason,
        confidence=outlook.confidence,
        supporting_posting_count=outlook.supporting_postings,
        methodology=outlook.methodology,
        limitations=list(outlook.limitations),
    )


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
    return outlook_to_brief(intelligence.outlook)


def determine_execution_status(
    intelligence: MarketIntelligence,
    *,
    controller=None,
) -> str:
    """Classify execution completeness independently of verification.

    Returns ``"complete"`` only when every retained posting has
    a completed relevance assessment and every occupational
    posting has a completed skill assessment. Deterministic
    fallback synthesis alone does not make execution incomplete;
    incomplete assessment coverage always does.
    """

    incomplete = (
        intelligence.market.context.failed_assessments
        + intelligence.market.context.pending_assessments
    )

    skills = intelligence.occupational_skills

    skill_incomplete = skills.failed_assessments + skills.pending_assessments

    degraded = bool(
        controller is not None and getattr(controller, "rate_limit_events", 0)
    )

    if incomplete or skill_incomplete or degraded:
        return "limited"

    return "complete"


def execution_limitations(
    intelligence: MarketIntelligence,
    *,
    controller=None,
) -> list[str]:
    """Explicit limitations for missing assessments and degradation."""

    limitations = []

    context = intelligence.market.context

    if context.failed_assessments:
        limitations.append(
            f"{context.failed_assessments} relevance assessments "
            "did not complete; their postings are excluded from "
            "verified analytical evidence."
        )

    if context.pending_assessments:
        limitations.append(
            f"{context.pending_assessments} relevance assessments remain pending."
        )

    skills = intelligence.occupational_skills

    if skills.failed_assessments or skills.pending_assessments:
        limitations.append(
            f"Skill extraction completed for "
            f"{skills.completed_assessments} of "
            f"{skills.total_postings} occupational postings; "
            "skill coverage is incomplete."
        )

    if controller is not None and getattr(controller, "rate_limit_events", 0):
        limitations.append(
            f"{getattr(controller, 'rate_limit_events', 0)} provider "
            "rate-limit event(s) triggered cooldown handling during execution."
        )

        diagnostics = list(getattr(controller, "rate_limit_diagnostics", []) or [])

        for diagnostic in reversed(diagnostics):
            wait = diagnostic.get("configured_max_wait_seconds")

            cooldown = diagnostic.get("cooldown_seconds")

            retry_after = diagnostic.get("provider_retry_after_seconds")

            if (
                isinstance(wait, (int, float))
                and isinstance(cooldown, (int, float))
                and cooldown > wait
            ):
                # Provider-reported facts are distinguished from
                # the local inference that processing stopped
                # because the cooldown exceeded the allowance.
                reported = (
                    f"the provider reported a {retry_after:g}-second retry delay"
                    if isinstance(retry_after, (int, float))
                    else "a cooldown was required"
                )

                limitations.append(
                    f"Provider rate limits required a {cooldown:g}-second "
                    f"cooldown ({reported}); the configured inference "
                    f"waiting allowance is {wait:g} seconds, so "
                    "remaining processing was stopped to avoid "
                    "unbounded waiting."
                )

                break

    return limitations


def generate_hiring_brief(
    state: dict,
    thread_id: str,
    llm=None,
    controller=None,
    settings=None,
) -> dict:
    if settings is None:
        from talent_scout.config import get_settings

        settings = get_settings()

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

    limitations.extend(execution_limitations(intelligence, controller=controller))

    execution_status = determine_execution_status(
        intelligence,
        controller=controller,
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
        "execution_status": execution_status,
        # Sanitized task-to-model allocation for this run; model
        # identifiers only, never credentials.
        "model_allocation": settings.effective_model_allocation(),
    }
