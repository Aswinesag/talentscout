from __future__ import annotations

from datetime import UTC, datetime

import pytest

from talent_scout.evidence.verification import (
    EvidenceVerificationError,
    create_insight,
    verify_selection,
)
from talent_scout.reporting.export import (
    atomic_write_text,
    file_digest,
)
from talent_scout.reporting.markdown import safe_text
from talent_scout.reporting.recommendations import (
    build_compensation_recommendation,
    build_recommendations,
    build_skills_recommendation,
)
from talent_scout.reporting.selection import (
    DiscretionarySelection,
    assemble_selection,
    deterministic_selection,
    is_actionable_skill,
)
from talent_scout.schemas.brief import (
    BriefNarrative,
    EvidenceCatalog,
    EvidenceMetric,
)


def metric(
    identifier,
    category,
    kind,
    *,
    label=None,
    count=0,
    denominator=20,
    confidence="Low",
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


@pytest.fixture
def catalog():
    return EvidenceCatalog(
        role="Software Engineer",
        location="Texas",
        country_code="us",
        reference_time=datetime.now(UTC),
        coverage="sufficient",
        exact_match_count=20,
        occupational_count=20,
        metrics=[
            metric(
                "count",
                "demand",
                "posting_count",
                count=20,
                value=20,
            ),
            metric(
                "employers",
                "demand",
                "employer_count",
                count=20,
                value=10,
            ),
            metric(
                "recent",
                "demand",
                "recent_postings",
                count=15,
                value=15,
            ),
            metric(
                "disclosure",
                "compensation",
                "salary_disclosure",
                value=0,
                percentage=0,
            ),
            metric(
                "salary-unavailable",
                "compensation",
                "salary_unavailable",
            ),
            metric(
                "python",
                "skills",
                "skill_frequency",
                label="Python",
                count=12,
                percentage=60,
            ),
            metric(
                "sql",
                "skills",
                "skill_frequency",
                label="SQL",
                count=10,
                percentage=50,
            ),
            metric(
                "noise",
                "skills",
                "skill_frequency",
                label="adoption playbooks",
                count=1,
                percentage=5,
            ),
        ],
    )


@pytest.fixture
def narrative(catalog):
    selection = deterministic_selection(catalog)

    index = {item.evidence_id: item for item in catalog.metrics}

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
        synthesis_method="deterministic_fallback",
    )


def test_mandatory_count_automatically_inserted(catalog):
    selection = assemble_selection(
        DiscretionarySelection(
            demand_evidence_ids=["employers"],
            skill_evidence_ids=["python"],
        ),
        catalog,
    )

    assert "count" in selection.demand_evidence_ids
    assert "count" in selection.summary_evidence_ids


def test_compensation_automatically_inserted(catalog):
    selection = assemble_selection(
        DiscretionarySelection(
            demand_evidence_ids=[],
            skill_evidence_ids=[],
        ),
        catalog,
    )

    assert selection.compensation_evidence_ids == [
        "disclosure",
        "salary-unavailable",
    ]


def test_empty_discretionary_selection_supported(catalog):
    selection = assemble_selection(
        DiscretionarySelection(
            demand_evidence_ids=[],
            skill_evidence_ids=[],
        ),
        catalog,
    )

    verify_selection(selection, catalog)


def test_unknown_discretionary_evidence_rejected(catalog):
    with pytest.raises(EvidenceVerificationError):
        assemble_selection(
            DiscretionarySelection(
                demand_evidence_ids=["invented"],
                skill_evidence_ids=[],
            ),
            catalog,
        )


def test_duplicate_discretionary_evidence_rejected(catalog):
    with pytest.raises(EvidenceVerificationError):
        assemble_selection(
            DiscretionarySelection(
                demand_evidence_ids=["recent", "recent"],
                skill_evidence_ids=[],
            ),
            catalog,
        )


def test_wrong_discretionary_category_rejected(catalog):
    with pytest.raises(EvidenceVerificationError):
        assemble_selection(
            DiscretionarySelection(
                demand_evidence_ids=["python"],
                skill_evidence_ids=[],
            ),
            catalog,
        )


def test_noisy_skill_rejected(catalog):
    with pytest.raises(EvidenceVerificationError):
        assemble_selection(
            DiscretionarySelection(
                demand_evidence_ids=[],
                skill_evidence_ids=["noise"],
            ),
            catalog,
        )


def test_fallback_excludes_noisy_skills(catalog):
    selection = deterministic_selection(catalog)

    assert "noise" not in selection.skill_evidence_ids


def test_fallback_selection_is_deterministic(catalog):
    assert deterministic_selection(catalog) == deterministic_selection(catalog)


def test_no_salary_recommendation_fabricated(catalog):
    recommendation = build_compensation_recommendation(catalog)

    assert recommendation.confidence == "Low"
    assert recommendation.supporting_posting_count == 0
    assert "Do not establish" in recommendation.recommendation


def test_salary_benchmark_recommendation(catalog):
    catalog.metrics = [
        item for item in catalog.metrics if item.kind != "salary_unavailable"
    ]

    catalog.metrics.append(
        metric(
            "salary-benchmark",
            "compensation",
            "salary_distribution",
            count=15,
            confidence="Medium",
            currency="USD",
            period="annual",
            value=120000,
            lower_bound=100000,
            upper_bound=140000,
        )
    )

    recommendation = build_compensation_recommendation(catalog)

    assert "USD" in recommendation.recommendation
    assert "120,000.00" in recommendation.recommendation
    assert "100,000.00" in recommendation.recommendation
    assert "140,000.00" in recommendation.recommendation


def test_low_confidence_salary_not_prescriptive(catalog):
    catalog.metrics = [
        item for item in catalog.metrics if item.kind != "salary_unavailable"
    ]

    catalog.metrics.append(
        metric(
            "salary-benchmark",
            "compensation",
            "salary_distribution",
            count=2,
            confidence="Low",
            currency="USD",
            period="annual",
            value=120000,
            lower_bound=100000,
            upper_bound=140000,
        )
    )

    recommendation = build_compensation_recommendation(catalog)

    assert "preliminary context" in recommendation.recommendation


def test_skill_support_counts_unique_postings(
    catalog,
    narrative,
):
    recommendation = build_skills_recommendation(
        catalog,
        narrative,
    )

    # SQL's ten supporting IDs overlap Python's twelve.
    assert recommendation.supporting_posting_count == 12


def test_skills_not_automatically_mandatory(
    catalog,
    narrative,
):
    recommendation = build_skills_recommendation(
        catalog,
        narrative,
    )

    assert "confirming their relevance" in (recommendation.recommendation)


def test_all_required_recommendations_present(
    catalog,
    narrative,
):
    recommendations = build_recommendations(
        catalog,
        narrative,
    )

    assert {item.recommendation_type for item in recommendations} == {
        "title",
        "compensation",
        "skills",
    }


def test_non_skill_metric_not_actionable(catalog):
    assert not is_actionable_skill(catalog.metrics[0])


def test_markdown_escapes_html():
    result = safe_text("<script>alert(1)</script>")

    assert "<script>" not in result
    assert "&lt;script&gt;" in result


def test_markdown_escapes_link_syntax():
    result = safe_text("[malicious](https://example.com)")

    assert "\\[" in result
    assert "\\(" in result


def test_atomic_text_export(tmp_path):
    path = tmp_path / "brief.md"

    atomic_write_text(
        path,
        "# Verified report\n",
    )

    assert path.read_text(encoding="utf-8") == "# Verified report\n"


def test_file_digest_changes_on_modification(tmp_path):
    path = tmp_path / "brief.md"

    atomic_write_text(path, "Original")
    original = file_digest(path)

    atomic_write_text(path, "Modified")

    assert original != file_digest(path)
