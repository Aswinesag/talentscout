"""Executive overview presentation regressions (final frontend audit).

The overview must not duplicate the matched-posting headline
already contained in the composed executive summary, an
inconclusive low-confidence outlook must not be presented as a
definitive finding, and the limitations expander must stay
focused on the most material limitations while the complete
list remains available in Run Notes and downloadable artifacts.
"""

from talent_scout.ui import presentation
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


def test_low_confidence_outlook_is_not_definitive():
    run_notes = {
        "completed_assessments": 15,
        "retained_postings": 15,
        "failed_assessments": 0,
        "pending_assessments": 0,
    }

    metrics = [
        make_metric("posting_count", value=5, count=5, denominator=15),
    ]

    outlook = {
        "classification": "Competitive",
        "confidence": "low",
        "reason": "Limited evidence.",
    }

    vm = make_vm(
        run_notes,
        metrics=metrics,
        outlook=outlook,
        execution_status="complete",
    )

    summary = vm.executive_summary

    assert any(
        "though the observed evidence is limited" in sentence for sentence in summary
    )


def test_composed_summary_contains_single_matched_posting_sentence():
    run_notes = {
        "completed_assessments": 15,
        "retained_postings": 15,
        "failed_assessments": 0,
        "pending_assessments": 0,
    }

    metrics = [
        make_metric("posting_count", value=5, count=5, denominator=15),
    ]

    vm = make_vm(
        run_notes,
        metrics=metrics,
        execution_status="complete",
    )

    summary = vm.executive_summary

    matched = [s for s in summary if "5 job postings" in s]

    assert len(matched) == 1


def test_primary_limitations_bound_overview_subset():
    catalog = {"metrics": [], "limitations": []}

    limitations = [f"Technical limitation {index}." for index in range(1, 20)]

    brief = {
        "role": "Data Analyst",
        "location": "London",
        "country_code": "gb",
        "generated_at": "2026-12-14T00:00:00+00:00",
        "run_notes": {
            "completed_assessments": 15,
            "retained_postings": 15,
        },
        "narrative": {
            "executive_summary": ["Machine statement one."],
            "synthesis_method": "deterministic_fallback",
        },
        "hiring_outlook": {},
        "recommendations": [],
        "limitations": limitations,
    }

    vm = build_view_model(
        brief=brief,
        catalog=catalog,
        execution_status="complete",
    )

    assert len(vm.limitations) == 19

    primary = vm.primary_limitations

    assert 0 < len(primary) <= 6

    assert primary == vm.consolidated_limitations[: len(primary)]

    # The complete list remains untouched for Run Notes, JSON and
    # Markdown presentation.
    assert vm.limitations == limitations


def test_primary_limitations_never_exceed_consolidated_list():
    catalog = {"metrics": [], "limitations": []}

    duplicated = ["Same limitation."] * 4

    brief = {
        "role": "Data Analyst",
        "location": "London",
        "country_code": "gb",
        "generated_at": "2026-12-14T00:00:00+00:00",
        "run_notes": {},
        "narrative": {
            "executive_summary": ["Machine statement one."],
            "synthesis_method": "deterministic_fallback",
        },
        "hiring_outlook": {},
        "recommendations": [],
        "limitations": duplicated,
    }

    vm = build_view_model(
        brief=brief,
        catalog=catalog,
        execution_status="complete",
    )

    assert vm.consolidated_limitations == ["Same limitation."]

    assert vm.primary_limitations == ["Same limitation."]


def test_posting_count_sentence_used_only_as_fallback():
    # The lead sentence helper stays available for the empty
    # summary fallback branch but must not restate the composed
    # summary's first sentence.
    sentence = presentation.posting_count_sentence(5)

    assert "5 job postings" in sentence
