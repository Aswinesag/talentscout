"""Composed executive summary and configuration presentation (Phase 6.6).

The primary recruiter-facing executive summary must be composed
deterministically from validated values, distinguishing no
assessments completed, completed without a confirmed match,
partial research with matches and complete research. The verified
narrative payload is never mutated and no LLM call is involved.
"""

from talent_scout.config import Settings
from talent_scout.ui.presentation import (
    configuration_rows,
)
from talent_scout.ui.view_models import build_view_model


def make_metric(kind, *, value=0, count=None, denominator=None, **overrides):
    metric = {
        "evidence_id": f"exact_match.test.{kind}",
        "category": "demand" if kind == "posting_count" else "test",
        "kind": kind,
        "cohort": "exact_match",
        "label": kind,
        "statement": "Fixture statement.",
        "value": value,
        "percentage": None,
        "supporting_posting_count": count if count is not None else value or 0,
        "denominator": denominator,
        "posting_ids": [],
        "confidence": "Medium",
        "methodology": "Fixture methodology.",
        "limitations": [],
    }

    metric.update(overrides)

    return metric


def make_vm(
    run_notes,
    *,
    metrics=None,
    outlook=None,
    narrative=None,
    execution_status="limited",
):
    catalog = {"metrics": metrics or [], "limitations": []}

    brief = {
        "role": "Data Analyst",
        "location": "London",
        "country_code": "gb",
        "generated_at": "2026-12-14T00:00:00+00:00",
        "run_notes": run_notes,
        "narrative": narrative
        or {
            "executive_summary": ["Machine statement one."],
            "synthesis_method": "deterministic_fallback",
        },
        "hiring_outlook": outlook or {},
        "recommendations": [],
        "limitations": [],
    }

    return build_view_model(
        brief=brief,
        catalog=catalog,
        execution_status=execution_status,
    )


def test_zero_completed_assessments_summary():
    vm = make_vm(
        {
            "retained_postings": 20,
            "completed_assessments": 0,
            "relevant_postings": 0,
        }
    )

    summary = vm.executive_summary

    assert summary == [
        (
            "We could not complete any of the 20 job posting "
            "assessments, so no posting could be confirmed as "
            "matching your hiring requirements."
        )
    ]


def test_complete_research_zero_matches():
    vm = make_vm(
        {
            "retained_postings": 20,
            "completed_assessments": 20,
            "relevant_postings": 0,
        },
        metrics=[make_metric("posting_count", value=0, count=0, denominator=20)],
    )

    summary = vm.executive_summary

    assert summary[0] == (
        "We assessed 20 job postings, but none could be "
        "confirmed as matching your hiring requirements."
    )

    assert summary[1] == (
        "There is insufficient evidence to establish reliable "
        "compensation or skill recommendations."
    )

    assert len(summary) == 2


def test_partial_research_zero_matches_uses_live_distribution():
    vm = make_vm(
        {
            "retained_postings": 20,
            "completed_assessments": 3,
            "relevant_postings": 0,
        }
    )

    summary = vm.executive_summary

    assert summary[0] == (
        "We completed three of the 20 job posting assessments, but "
        "none could be confirmed as matching your hiring "
        "requirements."
    )

    assert "insufficient evidence" in summary[1]


def test_partial_research_with_matches():
    vm = make_vm(
        {
            "retained_postings": 20,
            "completed_assessments": 3,
            "relevant_postings": 2,
        },
        metrics=[make_metric("posting_count", value=2, count=2, denominator=3)],
    )

    summary = vm.executive_summary

    assert summary[0] == (
        "We completed three of the 20 job posting assessments and "
        "identified 2 job postings that matched your hiring "
        "requirements."
    )


def test_complete_research_with_salary_and_outlook():
    vm = make_vm(
        {
            "retained_postings": 20,
            "completed_assessments": 20,
            "relevant_postings": 6,
        },
        metrics=[
            make_metric("posting_count", value=6, count=6, denominator=20),
            make_metric(
                "salary_distribution",
                value=70000.0,
                count=2,
                currency="USD",
            ),
        ],
        outlook={"classification": "Competitive"},
    )

    summary = vm.executive_summary

    assert len(summary) == 3

    assert "identified 6 job postings" in summary[0]

    # Provider provenance is described accurately.
    assert "non-predicted by the data provider" in summary[1]

    assert summary[2] == (
        "The observed posting activity points to a competitive hiring outlook."
    )


def test_zero_retrieved_postings_summary():
    vm = make_vm(
        {
            "retained_postings": 0,
            "completed_assessments": 0,
            "relevant_postings": 0,
        }
    )

    assert vm.executive_summary == [
        (
            "No job postings could be retrieved and retained for "
            "this research request, so no market benchmarks could "
            "be established."
        )
    ]


def test_missing_counts_fall_back_to_verified_narrative():
    narrative = {
        "executive_summary": [
            "Machine statement one.",
            "Machine statement one.",
            "Machine statement two.",
        ],
        "synthesis_method": "llm_verified",
    }

    vm = make_vm(
        {"retained_postings": "unknown"},
        narrative=narrative,
    )

    # Duplicates are still consolidated, but the verified narrative
    # is preserved when composition inputs are unavailable.
    assert vm.executive_summary == [
        "Machine statement one.",
        "Machine statement two.",
    ]


def test_configuration_rows_expose_operational_parameters_only():
    rows = configuration_rows(Settings())

    for label in (
        "Search target postings",
        "Maximum retained postings",
        "Relevance model",
        "Provider waiting allowance",
        "Primary model",
    ):
        assert label in rows

    joined = " ".join(rows.values()).casefold()

    assert "gsk_" not in joined

    assert "app_key" not in joined

    assert "app_id" not in joined
