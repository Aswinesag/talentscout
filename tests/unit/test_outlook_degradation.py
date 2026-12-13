"""Outlook consistency under provider degradation (Phase 6.4, Task 5).

Every scenario with sufficient validated research state must
produce a verified brief whose outlook equals the canonical
conversion of the trusted analytics outlook. Incomplete research
must remain limited. Deterministic provider-boundary doubles are
used; no live provider calls are performed.
"""

import pytest
from test_zero_match_reporting import (
    THREAD_ID,
    build_context,
    build_state,
    completed_skill,
)

from talent_scout.analytics.aggregation import analyze_market
from talent_scout.analytics.intelligence import build_market_intelligence
from talent_scout.processing.rate_limiter import InferenceWaitExceeded
from talent_scout.reporting.assembler import (
    determine_execution_status,
    generate_hiring_brief,
    outlook_to_brief,
)
from talent_scout.schemas.brief import BriefRunNotes, HiringBrief


def make_degraded_intelligence(
    make_posting,
    reference_time,
    *,
    completed=20,
    failed=0,
    pending=0,
    skill_count=20,
    count=20,
    exact_count=None,
    coverage=None,
    retained=None,
):
    occupational = [make_posting(str(i)) for i in range(count)]

    if exact_count is None:
        exact_count = min(count, completed)

    if retained is None:
        retained = count

    if coverage is None:
        coverage = "incomplete" if (failed or pending) else "limited"

    context = build_context(
        reference_time,
        completed=completed,
        failed=failed,
        pending=pending,
        retained=retained,
        coverage=coverage,
    )

    market = analyze_market(
        exact_postings=occupational[:exact_count],
        occupational_postings=occupational,
        context=context,
    )

    skills = [
        completed_skill(make_posting, str(i)) for i in range(min(skill_count, count))
    ]

    return (
        build_market_intelligence(
            market,
            assessments=skills,
            minimum_postings=5,
            has_mandatory_constraints=False,
        ),
        occupational,
        skills,
    )


def assert_outlook_matches_trusted(result, intelligence):
    assert result["hiring_brief"]["hiring_outlook"] == outlook_to_brief(
        intelligence.outlook
    ).model_dump(mode="json")


# ---------------------------------------------------------------------------
# Scenario 1: partial relevance assessments
# ---------------------------------------------------------------------------


def test_partial_relevance_produces_verified_limited_brief(
    make_analytics_posting,
    analytics_reference_time,
):
    intelligence, occupational, skills = make_degraded_intelligence(
        make_analytics_posting,
        analytics_reference_time,
        completed=17,
        pending=3,
        count=17,
        retained=20,
    )

    result = generate_hiring_brief(
        build_state(intelligence, occupational=occupational, skills=skills),
        THREAD_ID,
    )

    assert result["brief_status"] == "verified"
    assert result["execution_status"] == "limited"

    assert_outlook_matches_trusted(result, intelligence)

    notes = " ".join(result["hiring_brief"]["limitations"])

    assert "pending" in notes.casefold()


# ---------------------------------------------------------------------------
# Scenario 2: partial skill assessments
# ---------------------------------------------------------------------------


def test_partial_skills_produce_verified_limited_brief(
    make_analytics_posting,
    analytics_reference_time,
):
    intelligence, occupational, skills = make_degraded_intelligence(
        make_analytics_posting,
        analytics_reference_time,
        skill_count=15,
    )

    assert intelligence.occupational_skills.completed_assessments == 15

    result = generate_hiring_brief(
        build_state(intelligence, occupational=occupational, skills=skills),
        THREAD_ID,
    )

    assert result["brief_status"] == "verified"
    assert result["execution_status"] == "limited"

    assert_outlook_matches_trusted(result, intelligence)

    notes = " ".join(result["hiring_brief"]["limitations"])

    assert "skill coverage is incomplete" in notes.casefold()


# ---------------------------------------------------------------------------
# Scenario 3: provider rate-limit events
# ---------------------------------------------------------------------------


def test_rate_limit_events_produce_verified_limited_brief(
    make_analytics_posting,
    analytics_reference_time,
):
    from types import SimpleNamespace

    intelligence, occupational, skills = make_degraded_intelligence(
        make_analytics_posting,
        analytics_reference_time,
    )

    controller = SimpleNamespace(rate_limit_events=2)

    assert determine_execution_status(intelligence, controller=controller) == "limited"

    result = generate_hiring_brief(
        build_state(intelligence, occupational=occupational, skills=skills),
        THREAD_ID,
        llm=None,
        controller=controller,
    )

    assert result["brief_status"] == "verified"
    assert result["execution_status"] == "limited"

    assert_outlook_matches_trusted(result, intelligence)

    notes = " ".join(result["hiring_brief"]["limitations"])

    assert "rate-limit" in notes.casefold()


# ---------------------------------------------------------------------------
# Scenario 4: cooldown exceeding the waiting budget
# ---------------------------------------------------------------------------


class CooldownController:
    """Provider boundary double: synthesis admission is impossible."""

    rate_limit_events = 1

    def acquire(self, messages, *, task, posting_count):
        raise InferenceWaitExceeded(
            "Cooldown window exceeded the maximum waiting budget."
        )


class RejectionLlm:
    def with_structured_output(self, *args, **kwargs):
        from types import SimpleNamespace

        return SimpleNamespace()


def test_cooldown_exceeding_waiting_budget_falls_back_deterministically(
    make_analytics_posting,
    analytics_reference_time,
):
    intelligence, occupational, skills = make_degraded_intelligence(
        make_analytics_posting,
        analytics_reference_time,
    )

    result = generate_hiring_brief(
        build_state(intelligence, occupational=occupational, skills=skills),
        THREAD_ID,
        llm=RejectionLlm(),
        controller=CooldownController(),
    )

    assert result["brief_status"] == "verified"

    assert result["execution_status"] == "limited"

    assert result["synthesis_statistics"]["fallback_used"] is True

    assert_outlook_matches_trusted(result, intelligence)

    # A verified deterministic fallback is valid, not invalid.
    brief = HiringBrief.model_validate(result["hiring_brief"])

    assert brief.hiring_outlook.classification == (intelligence.outlook.outlook)


# ---------------------------------------------------------------------------
# Scenario 5: occupational matches with zero confirmed matches
# ---------------------------------------------------------------------------


def test_zero_confirmed_matches_outlook_stays_consistent(
    make_analytics_posting,
    analytics_reference_time,
):
    intelligence, occupational, skills = make_degraded_intelligence(
        make_analytics_posting,
        analytics_reference_time,
        exact_count=0,
        coverage="empty",
    )

    assert intelligence.market.exact_match.demand.posting_count == 0
    assert intelligence.market.occupational.demand.posting_count == 20
    assert intelligence.outlook.supporting_postings == 0

    result = generate_hiring_brief(
        build_state(intelligence, occupational=occupational, skills=skills),
        THREAD_ID,
    )

    assert result["brief_status"] == "verified"

    assert_outlook_matches_trusted(result, intelligence)


# ---------------------------------------------------------------------------
# Assessment-count invariants (Task 6)
# ---------------------------------------------------------------------------


def brief_notes(**overrides):
    base = {
        "thread_id": THREAD_ID,
        "original_request": "Data Analyst in Bangalore",
        "clarifications": [],
        "warnings": [],
        "raw_postings_received": 50,
        "retained_postings": 20,
        "occupational_postings": 12,
        "relevant_postings": 5,
        "completed_assessments": 20,
        "failed_assessments": 0,
        "pending_assessments": 0,
        "broadening_attempts": 0,
        "lookback_days": 30,
        "coverage": "sufficient",
        "assumptions": [],
    }

    base.update(overrides)

    return BriefRunNotes.model_validate(base)


def test_assessment_count_invariants_are_enforced():
    # Valid hierarchy reconciles.
    brief_notes()

    with pytest.raises(ValueError, match="exceed completed assessments"):
        brief_notes(
            relevant_postings=6,
            completed_assessments=3,
            failed_assessments=17,
        )

    # Boundary equality is allowed.
    brief_notes(
        relevant_postings=6,
        completed_assessments=6,
        failed_assessments=14,
        occupational_postings=6,
    )

    # Empty cohort: zero confirmed matches with zero completed
    # assessments is valid and invents nothing.
    brief_notes(
        raw_postings_received=0,
        retained_postings=0,
        occupational_postings=0,
        relevant_postings=0,
        completed_assessments=0,
        coverage="empty",
    )


def test_market_analytics_rejects_cohort_inconsistency(
    make_analytics_posting,
    analytics_reference_time,
):
    from talent_scout.analytics.aggregation import analyze_market

    exact = [make_analytics_posting(str(i)) for i in range(3)]

    occupational = [make_analytics_posting(str(i)) for i in range(10)]

    context = build_context(
        analytics_reference_time,
        completed=10,
        retained=10,
        coverage="limited",
    )

    analyze_market(
        exact_postings=exact,
        occupational_postings=occupational,
        context=context,
    )

    # Exact cohort must be a subset of the occupational cohort.
    outsider = make_analytics_posting("outsider")

    with pytest.raises(ValueError):
        analyze_market(
            exact_postings=exact + [outsider],
            occupational_postings=occupational,
            context=context,
        )


def test_presentation_cannot_exceed_completed_assessments(
    make_analytics_posting,
    analytics_reference_time,
):
    from talent_scout.ui import presentation

    intelligence, occupational, skills = make_degraded_intelligence(
        make_analytics_posting,
        analytics_reference_time,
        completed=3,
        failed=17,
        skill_count=3,
        count=3,
        retained=20,
    )

    market = intelligence.market

    # Production invariants bound the displayable counts.
    confirmed = market.exact_match.demand.posting_count

    completed = market.context.completed_assessments

    assert confirmed <= completed

    sentence = presentation.assessment_completeness_sentence(
        completed,
        market.context.retained_postings,
    )

    completed_word = presentation.number_word(completed)

    assert completed_word in sentence
    assert str(market.context.retained_postings) in sentence

    # Presentation never mutates the trusted analytics objects.
    before = intelligence.outlook.model_dump()

    presentation.posting_count_sentence(confirmed)

    assert intelligence.outlook.model_dump() == before
