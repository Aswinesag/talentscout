"""Actionable skill recommendation tests (Phase 5D/D3).

Contextual phrases are never actionable competencies; domain
knowledge remains valid evidence but is separated from
transferable skills; supporting counts use the union of
referenced posting IDs.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from talent_scout.analytics.skill_quality import classify_competency
from talent_scout.evidence.verification import create_insight
from talent_scout.reporting.recommendations import build_skills_recommendation
from talent_scout.reporting.selection import (
    deterministic_selection,
    is_actionable_skill,
    ranked_skills,
)
from talent_scout.schemas.brief import BriefNarrative, EvidenceCatalog, EvidenceMetric


def metric(
    identifier,
    *,
    label,
    kind="skill_frequency",
    category="skills",
    count=0,
    denominator=20,
    percentage=None,
    confidence="Medium",
    competency_category=None,
    statement=None,
    **kwargs,
):
    return EvidenceMetric(
        evidence_id=identifier,
        category=category,
        kind=kind,
        cohort="exact_match",
        label=label,
        statement=statement or f"Verified statement for {label}.",
        supporting_posting_count=count,
        denominator=denominator,
        posting_ids=[f"posting-{index}" for index in range(count)],
        percentage=percentage,
        competency_category=competency_category,
        confidence=confidence,
        confidence_reasons=["Regression fixture."],
        methodology="Deterministic test fixture.",
        **kwargs,
    )


def build_catalog(skill_metrics):
    """Catalog with mandatory demand and compensation metrics."""

    return EvidenceCatalog(
        role="Derivatives Operations Analyst",
        location="London",
        country_code="gb",
        reference_time=datetime.now(UTC),
        coverage="sufficient",
        exact_match_count=20,
        occupational_count=20,
        metrics=[
            metric(
                "count",
                label="Confirmed posting count",
                kind="posting_count",
                category="demand",
                count=20,
                value=20,
            ),
            metric(
                "employers",
                label="Unique identified employers",
                kind="employer_count",
                category="demand",
                count=20,
                value=10,
            ),
            metric(
                "recent",
                label="Postings from the last seven days",
                kind="recent_postings",
                category="demand",
                count=15,
                value=15,
            ),
            metric(
                "disclosure",
                label="Salary disclosure rate",
                kind="salary_disclosure",
                category="compensation",
            ),
            metric(
                "salary-unavailable",
                label="Salary benchmark unavailable",
                kind="salary_unavailable",
                category="compensation",
            ),
            *skill_metrics,
        ],
    )


CONTEXTUAL_CASES = [
    "self-driven",
    "digital",
    "results-oriented",
]


@pytest.mark.parametrize("label", CONTEXTUAL_CASES)
def test_contextual_labels_are_not_actionable(label):
    item = metric(label, label=label, count=5)

    assert classify_competency(item.label, item.statement, None) == "contextual"
    assert not is_actionable_skill(item)


def test_noisy_labels_are_rejected():
    item = metric("noise", label="adoption playbooks", count=3)

    assert not is_actionable_skill(item)


def test_domain_knowledge_remains_valid_evidence():
    item = metric(
        "domain",
        label="derivatives processing environment",
        count=6,
        competency_category="domain",
        statement=(
            "Experience with a derivatives processing environment was required."
        ),
    )

    assert (
        classify_competency(
            item.label,
            item.statement,
            item.competency_category,
        )
        == "domain"
    )
    assert is_actionable_skill(item)


def test_transferable_competency_is_actionable():
    item = metric("python", label="Python", count=12, competency_category="technical")

    assert classify_competency(
        item.label,
        item.statement,
        item.competency_category,
    ) in {"technical", "tool", "methodology", "interpersonal", "certification"}
    assert is_actionable_skill(item)


def test_ranked_skills_prefer_transferable_competencies():
    domain = metric(
        "domain",
        label="derivatives processing environment",
        count=18,
        percentage=90,
        confidence="High",
        competency_category="domain",
    )

    technical = metric(
        "sql",
        label="SQL",
        count=8,
        percentage=40,
        confidence="High",
        competency_category="technical",
    )

    ranked = ranked_skills(build_catalog([domain, technical]))

    assert ranked[0].evidence_id == "sql"
    assert "domain" in [item.evidence_id for item in ranked]


def narrative_for(catalog, skill_ids):
    selection = deterministic_selection(catalog)

    index = {item.evidence_id: item for item in catalog.metrics}

    return BriefNarrative(
        executive_summary=[
            index[key].statement for key in selection.summary_evidence_ids
        ],
        summary_evidence_ids=selection.summary_evidence_ids,
        demand_insights=[],
        compensation_insights=[],
        skill_insights=[create_insight(index[key]) for key in skill_ids],
        synthesis_method="deterministic_fallback",
    )


def test_domain_only_recommendation_defers_to_hiring_manager():
    domain = metric(
        "domain",
        label="derivatives processing environment",
        count=6,
        percentage=30,
        competency_category="domain",
    )

    catalog = build_catalog([domain])
    narrative = narrative_for(catalog, ["domain"])

    recommendation = build_skills_recommendation(catalog, narrative)

    assert "Validate the following role-specific observations" in (
        recommendation.recommendation
    )
    assert any(
        "require validation against the requested occupation" in item
        for item in recommendation.limitations
    )


def test_frequent_transferable_skills_recommended():
    python = metric(
        "python",
        label="Python",
        count=12,
        percentage=60,
        competency_category="technical",
    )

    catalog = build_catalog([python])
    narrative = narrative_for(catalog, ["python"])

    recommendation = build_skills_recommendation(catalog, narrative)

    assert "frequently observed competencies" in recommendation.recommendation
    assert "confirming their relevance" in recommendation.recommendation


def test_no_actionable_skills_recommends_manager_validation():
    contextual = metric("soft", label="self-driven", count=4)

    catalog = build_catalog([contextual])
    narrative = narrative_for(catalog, ["soft"])

    recommendation = build_skills_recommendation(catalog, narrative)

    assert "hiring manager" in recommendation.recommendation
    assert recommendation.confidence == "Low"


def test_supporting_count_is_union_of_posting_ids():
    python = metric(
        "python",
        label="Python",
        count=12,
        percentage=60,
        competency_category="technical",
    )

    sql = metric(
        "sql",
        label="SQL",
        count=10,
        percentage=50,
        competency_category="technical",
    )

    catalog = build_catalog([python, sql])
    narrative = narrative_for(catalog, ["python", "sql"])

    recommendation = build_skills_recommendation(catalog, narrative)

    # SQL's ten supporting IDs overlap Python's twelve.
    assert recommendation.supporting_posting_count == 12


def test_no_forced_recommendation_count():
    single = metric(
        "sql",
        label="SQL",
        count=3,
        percentage=15,
        competency_category="technical",
    )

    catalog = build_catalog([single])
    selection = deterministic_selection(catalog)

    assert selection.skill_evidence_ids == ["sql"]


def test_empty_skill_evidence_uses_unavailable_metric():
    unavailable = EvidenceMetric(
        evidence_id="skills-unavailable",
        category="skills",
        kind="skill_unavailable",
        cohort="exact_match",
        label="Verified skill evidence unavailable",
        statement="No verified skill mentions were available.",
        supporting_posting_count=0,
        denominator=20,
        posting_ids=[],
        confidence="Low",
        confidence_reasons=["No verified competency evidence."],
        methodology="Deterministic test fixture.",
    )

    catalog = build_catalog([])
    catalog.metrics.append(unavailable)

    selection = deterministic_selection(catalog)

    assert selection.skill_evidence_ids == ["skills-unavailable"]
