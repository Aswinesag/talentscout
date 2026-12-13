from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from talent_scout.evidence.verification import (
    EvidenceVerificationError,
    create_insight,
    verify_narrative,
    verify_selection,
)
from talent_scout.reporting.synthesis import (
    build_synthesis_messages,
    build_synthesis_payload,
)
from talent_scout.schemas.brief import (
    BriefNarrative,
    BriefSelection,
    EvidenceCatalog,
    EvidenceMetric,
)


def make_metric(
    evidence_id,
    category,
    kind,
    *,
    cohort="exact_match",
    count=0,
    denominator=7,
    value=None,
    percentage=None,
):
    return EvidenceMetric(
        evidence_id=evidence_id,
        category=category,
        kind=kind,
        cohort=cohort,
        label=kind,
        statement=f"Verified statement for {evidence_id}.",
        value=value,
        percentage=percentage,
        supporting_posting_count=count,
        denominator=denominator,
        posting_ids=[f"posting-{index}" for index in range(count)],
        confidence="Low",
        confidence_reasons=["Limited test sample."],
        methodology="Isolated regression fixture.",
    )


@pytest.fixture
def catalog():
    return EvidenceCatalog(
        role="Data Analyst",
        location="Bangalore",
        country_code="in",
        reference_time=datetime.now(UTC),
        coverage="sufficient",
        exact_match_count=7,
        occupational_count=10,
        metrics=[
            make_metric(
                "exact_match.demand.count",
                "demand",
                "posting_count",
                count=7,
                value=7,
            ),
            make_metric(
                "exact_match.demand.employers",
                "demand",
                "employer_count",
                count=7,
                value=6,
            ),
            make_metric(
                "exact_match.demand.recent",
                "demand",
                "recent_postings",
                count=4,
                value=4,
            ),
            make_metric(
                "exact_match.compensation.disclosure",
                "compensation",
                "salary_disclosure",
                value=0,
                percentage=0,
            ),
            make_metric(
                "exact_match.compensation.unavailable",
                "compensation",
                "salary_unavailable",
            ),
            make_metric(
                "exact_match.skills.001",
                "skills",
                "skill_frequency",
                count=2,
                value=2,
                percentage=28.57,
            ),
            make_metric(
                "occupational.demand.count",
                "demand",
                "posting_count",
                cohort="occupational",
                count=10,
                denominator=10,
                value=10,
            ),
        ],
    )


@pytest.fixture
def selection():
    return BriefSelection(
        summary_evidence_ids=[
            "exact_match.demand.count",
            "exact_match.compensation.unavailable",
        ],
        demand_evidence_ids=[
            "exact_match.demand.count",
            "exact_match.demand.employers",
            "exact_match.demand.recent",
        ],
        compensation_evidence_ids=[
            "exact_match.compensation.disclosure",
            "exact_match.compensation.unavailable",
        ],
        skill_evidence_ids=[
            "exact_match.skills.001",
        ],
    )


@pytest.fixture
def narrative(catalog, selection):
    index = {metric.evidence_id: metric for metric in catalog.metrics}

    return BriefNarrative(
        executive_summary=[
            index[key].statement for key in selection.summary_evidence_ids
        ],
        summary_evidence_ids=selection.summary_evidence_ids,
        demand_insights=[
            create_insight(index[key]) for key in selection.demand_evidence_ids
        ],
        compensation_insights=[
            create_insight(index[key]) for key in selection.compensation_evidence_ids
        ],
        skill_insights=[
            create_insight(index[key]) for key in selection.skill_evidence_ids
        ],
        synthesis_method="llm_verified",
    )


def test_valid_selection(catalog, selection):
    verify_selection(selection, catalog)


def test_unknown_evidence_rejected(catalog, selection):
    selection.skill_evidence_ids = ["invented.skill"]

    with pytest.raises(EvidenceVerificationError):
        verify_selection(selection, catalog)


def test_duplicate_evidence_rejected(catalog, selection):
    selection.demand_evidence_ids = [
        "exact_match.demand.count",
        "exact_match.demand.count",
    ]

    with pytest.raises(EvidenceVerificationError):
        verify_selection(selection, catalog)


def test_cross_cohort_selection_rejected(catalog, selection):
    selection.demand_evidence_ids = [
        "exact_match.demand.count",
        "occupational.demand.count",
    ]

    with pytest.raises(EvidenceVerificationError):
        verify_selection(selection, catalog)


def test_wrong_category_rejected(catalog, selection):
    selection.skill_evidence_ids = [
        "exact_match.demand.count",
    ]

    with pytest.raises(EvidenceVerificationError):
        verify_selection(selection, catalog)


def test_summary_requires_posting_count(catalog, selection):
    selection.summary_evidence_ids = [
        "exact_match.demand.employers",
        "exact_match.compensation.unavailable",
    ]

    with pytest.raises(EvidenceVerificationError):
        verify_selection(selection, catalog)


def test_demand_requires_posting_count(catalog, selection):
    selection.demand_evidence_ids = [
        "exact_match.demand.employers",
    ]

    with pytest.raises(EvidenceVerificationError):
        verify_selection(selection, catalog)


def test_salary_disclosure_required(catalog, selection):
    selection.compensation_evidence_ids = [
        "exact_match.compensation.unavailable",
    ]

    with pytest.raises(EvidenceVerificationError):
        verify_selection(selection, catalog)


def test_missing_salary_must_be_disclosed(catalog, selection):
    selection.compensation_evidence_ids = [
        "exact_match.compensation.disclosure",
    ]

    with pytest.raises(EvidenceVerificationError):
        verify_selection(selection, catalog)


def test_empty_skill_evidence_supported(catalog, selection):
    catalog.metrics = [
        metric for metric in catalog.metrics if metric.category != "skills"
    ] + [
        make_metric(
            "exact_match.skills.unavailable",
            "skills",
            "skill_unavailable",
        )
    ]

    selection.skill_evidence_ids = [
        "exact_match.skills.unavailable",
    ]

    verify_selection(selection, catalog)


def test_valid_narrative(catalog, narrative):
    verify_narrative(narrative, catalog)


def test_fabricated_summary_rejected(catalog, narrative):
    narrative.executive_summary[0] = "There are 10,000 active job openings."

    with pytest.raises(EvidenceVerificationError):
        verify_narrative(narrative, catalog)


def test_modified_insight_rejected(catalog, narrative):
    narrative.skill_insights[0].statement = "SQL is required by 80% of employers."

    with pytest.raises(EvidenceVerificationError):
        verify_narrative(narrative, catalog)


def test_inflated_confidence_rejected(catalog, narrative):
    narrative.skill_insights[0].confidence = "High"

    with pytest.raises(EvidenceVerificationError):
        verify_narrative(narrative, catalog)


def test_modified_denominator_rejected(catalog, narrative):
    narrative.skill_insights[0].denominator = 10

    with pytest.raises(EvidenceVerificationError):
        verify_narrative(narrative, catalog)


def test_modified_posting_reference_rejected(catalog, narrative):
    narrative.skill_insights[0].posting_ids[0] = "fabricated-posting"

    with pytest.raises(EvidenceVerificationError):
        verify_narrative(narrative, catalog)


def test_duplicate_catalog_identifier_rejected(catalog):
    payload = catalog.model_dump(mode="json")
    payload["metrics"].append(payload["metrics"][0])

    with pytest.raises(ValidationError):
        EvidenceCatalog.model_validate(payload)


def test_evidence_count_mismatch_rejected():
    metric = make_metric(
        "test.metric",
        "skills",
        "skill_frequency",
        count=2,
    )

    payload = metric.model_dump()
    payload["supporting_posting_count"] = 5

    with pytest.raises(ValidationError):
        EvidenceMetric.model_validate(payload)


def test_compact_payload_excludes_posting_ids(catalog):
    payload = build_synthesis_payload(catalog)

    for metric in payload["metrics"]:
        assert "posting_ids" not in metric
        assert "confidence_reasons" not in metric


def test_compact_payload_excludes_occupational_metrics(catalog):
    payload = build_synthesis_payload(catalog)

    assert all(item["id"].startswith("exact_match.") for item in payload["metrics"])


def test_synthesis_message_structure(catalog):
    messages = build_synthesis_messages(catalog)

    assert len(messages) == 2
    assert messages[0].type == "system"
    assert messages[1].type == "human"


def test_llm_schema_rejects_arbitrary_salary(selection):
    payload = selection.model_dump()

    payload["recommended_salary"] = 100000

    with pytest.raises(ValidationError):
        BriefSelection.model_validate(payload)
