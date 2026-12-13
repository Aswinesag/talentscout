"""Mandatory demand evidence tests (Phase 5D/D1).

The hiring narrative must not be able to omit confirmed posting
volume, identified employers or posting recency; these evidence
categories are inserted deterministically before any
discretionary selection.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from talent_scout.evidence.verification import (
    EvidenceVerificationError,
    verify_selection,
)
from talent_scout.reporting.selection import (
    DiscretionarySelection,
    assemble_selection,
    deterministic_selection,
    leading_employer_metric,
    mandatory_demand_ids,
)
from talent_scout.schemas.brief import EvidenceCatalog, EvidenceMetric


def metric(
    identifier,
    category,
    kind,
    *,
    label=None,
    count=0,
    denominator=20,
    confidence="Medium",
    **kwargs,
):
    return EvidenceMetric(
        evidence_id=identifier,
        category=category,
        kind=kind,
        cohort="exact_match",
        label=label or kind,
        statement=f"Verified statement for {identifier}.",
        supporting_posting_count=count,
        denominator=denominator,
        posting_ids=[f"posting-{index}" for index in range(count)],
        confidence=confidence,
        confidence_reasons=["Regression fixture."],
        methodology="Deterministic test fixture.",
        **kwargs,
    )


def build_catalog(*, include_employer=True, include_recency=True):
    metrics = [
        metric("count", "demand", "posting_count", count=20, value=20),
        metric("employers", "demand", "employer_count", count=20, value=10),
    ]

    if include_recency:
        metrics.append(
            metric("recent", "demand", "recent_postings", count=15, value=15)
        )

    if include_employer:
        metrics.append(
            metric(
                "acme",
                "demand",
                "employer_frequency",
                label="Acme Analytics",
                count=8,
                percentage=40,
            )
        )

    metrics.extend(
        [
            metric("disclosure", "compensation", "salary_disclosure"),
            metric("salary-unavailable", "compensation", "salary_unavailable"),
            metric("python", "skills", "skill_frequency", label="Python", count=12),
        ]
    )

    return EvidenceCatalog(
        role="Software Engineer",
        location="Texas",
        country_code="us",
        reference_time=datetime.now(UTC),
        coverage="sufficient",
        exact_match_count=20,
        occupational_count=20,
        metrics=metrics,
    )


@pytest.fixture
def catalog():
    return build_catalog()


def test_mandatory_demand_ids_cover_all_categories(catalog):
    identifiers = mandatory_demand_ids(catalog)

    assert "count" in identifiers
    assert "employers" in identifiers
    assert "recent" in identifiers
    assert "acme" in identifiers


def test_leading_employer_metric_selected(catalog):
    employer = leading_employer_metric(catalog)

    assert employer is not None
    assert employer.evidence_id == "acme"
    assert employer.supporting_posting_count == 8


def test_mandatory_demand_evidence_cannot_be_omitted(catalog):
    selection = assemble_selection(
        DiscretionarySelection(
            demand_evidence_ids=[],
            skill_evidence_ids=["python"],
        ),
        catalog,
    )

    for identifier in mandatory_demand_ids(catalog):
        assert identifier in selection.demand_evidence_ids

    verify_selection(selection, catalog)


def test_mandatory_evidence_survives_discretionary_overlap(catalog):
    selection = assemble_selection(
        DiscretionarySelection(
            demand_evidence_ids=["employers"],
            skill_evidence_ids=[],
        ),
        catalog,
    )

    assert selection.demand_evidence_ids.count("count") == 1
    assert "count" in selection.summary_evidence_ids
    assert len(selection.demand_evidence_ids) == len(set(selection.demand_evidence_ids))


def test_deterministic_selection_includes_mandatory_demand(catalog):
    selection = deterministic_selection(catalog)

    for identifier in mandatory_demand_ids(catalog):
        assert identifier in selection.demand_evidence_ids


def test_missing_leading_employer_handled_explicitly():
    catalog = build_catalog(include_employer=False)

    assert leading_employer_metric(catalog) is None

    selection = assemble_selection(
        DiscretionarySelection(demand_evidence_ids=[], skill_evidence_ids=[]),
        catalog,
    )

    verify_selection(selection, catalog)


def test_missing_recency_metric_fails_loudly():
    catalog = build_catalog(include_recency=False)

    with pytest.raises(EvidenceVerificationError):
        mandatory_demand_ids(catalog)


def test_discretionary_demand_budget_is_two():
    with pytest.raises(ValidationError):
        DiscretionarySelection(
            demand_evidence_ids=["employers", "recent", "acme"],
            skill_evidence_ids=[],
        )


def test_assembled_demand_ids_respect_catalog_budget(catalog):
    selection = assemble_selection(
        DiscretionarySelection(demand_evidence_ids=[], skill_evidence_ids=[]),
        catalog,
    )

    assert len(selection.demand_evidence_ids) <= 6
    assert len(set(selection.demand_evidence_ids)) == len(selection.demand_evidence_ids)
