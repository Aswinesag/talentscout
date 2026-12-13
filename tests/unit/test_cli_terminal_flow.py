from pathlib import Path
from unittest.mock import Mock

import pytest

from talent_scout import cli

THREAD_ID = "5275f163-724f-4ae9-ac6c-8ecea95d5774"


@pytest.fixture
def terminal_dependencies(monkeypatch):
    dependencies = {}

    for name in (
        "print_run_notes",
        "print_retrieval_results",
        "print_market_intelligence",
        "export_retrieval_artifacts",
        "export_intelligence_artifacts",
    ):
        dependency = Mock()

        monkeypatch.setattr(
            cli,
            name,
            dependency,
        )

        dependencies[name] = dependency

    dependencies["export_retrieval_artifacts"].return_value = Path(
        "artifacts/retrieval/test"
    )

    dependencies["export_intelligence_artifacts"].return_value = Path(
        "artifacts/analytics/test"
    )

    validator = Mock()

    monkeypatch.setattr(
        cli,
        "MarketIntelligence",
        validator,
    )

    dependencies["validator"] = validator

    return dependencies


@pytest.fixture
def terminal_result():
    plan = Mock()
    plan.model_dump.return_value = {
        "primary_title": "Data Analyst",
        "title_variants": ["Data Analyst"],
        "location": "London",
        "country_code": "gb",
    }

    return {
        "status": "retrieval_complete",
        "search_plan": plan,
        "retrieval_statistics": {
            "unique_postings": 10,
        },
        "analytics_status": "complete",
        "market_intelligence": {
            "schema_version": "3.1",
        },
    }


def test_full_execution_exports_both_artifact_sets(
    terminal_dependencies,
    terminal_result,
):
    code = cli.handle_terminal_result(
        terminal_result,
        THREAD_ID,
    )

    assert code == 0

    terminal_dependencies["export_retrieval_artifacts"].assert_called_once_with(
        terminal_result,
        THREAD_ID,
    )

    terminal_dependencies["export_intelligence_artifacts"].assert_called_once_with(
        terminal_result,
        THREAD_ID,
    )

    terminal_dependencies["print_market_intelligence"].assert_called_once_with(
        terminal_result
    )


def test_limited_intelligence_is_exported(
    terminal_dependencies,
    terminal_result,
):
    terminal_result["status"] = "retrieval_limited"
    terminal_result["analytics_status"] = "limited"

    assert (
        cli.handle_terminal_result(
            terminal_result,
            THREAD_ID,
        )
        == 0
    )

    terminal_dependencies["export_intelligence_artifacts"].assert_called_once()


def test_plan_only_does_not_require_retrieval(
    terminal_dependencies,
    terminal_result,
):
    result = {
        "status": "ready",
        "search_plan": terminal_result["search_plan"],
    }

    assert (
        cli.handle_terminal_result(
            result,
            THREAD_ID,
            plan_only=True,
        )
        == 0
    )

    terminal_dependencies["export_retrieval_artifacts"].assert_not_called()

    terminal_dependencies["export_intelligence_artifacts"].assert_not_called()


def test_retrieval_only_skips_intelligence(
    terminal_dependencies,
    terminal_result,
):
    assert (
        cli.handle_terminal_result(
            terminal_result,
            THREAD_ID,
            retrieval_only=True,
        )
        == 0
    )

    terminal_dependencies["export_retrieval_artifacts"].assert_called_once()

    terminal_dependencies["export_intelligence_artifacts"].assert_not_called()


def test_missing_intelligence_is_not_success(
    terminal_dependencies,
    terminal_result,
):
    terminal_result.pop("market_intelligence")

    assert (
        cli.handle_terminal_result(
            terminal_result,
            THREAD_ID,
        )
        == 1
    )

    terminal_dependencies["export_retrieval_artifacts"].assert_called_once()

    terminal_dependencies["export_intelligence_artifacts"].assert_not_called()


def test_analytics_failure_preserves_retrieval(
    terminal_dependencies,
    terminal_result,
):
    terminal_result["status"] = "failed"
    terminal_result["errors"] = ["finalize_intelligence: ValidationError."]
    # An analytics failure leaves no completed market
    # intelligence to preserve; the analytics export must not
    # fabricate one.
    terminal_result.pop("market_intelligence")
    terminal_result["analytics_status"] = "running"

    assert (
        cli.handle_terminal_result(
            terminal_result,
            THREAD_ID,
        )
        == 1
    )

    terminal_dependencies["export_retrieval_artifacts"].assert_called_once()

    terminal_dependencies["export_intelligence_artifacts"].assert_not_called()


def test_reporting_failure_preserves_available_analytics(
    terminal_dependencies,
    terminal_result,
):
    """A reporting failure must still preserve completed analytics.

    The CLI matches the frontend: when market intelligence
    completed before the hiring brief failed, the analytics
    artifacts are exported for inspection even though the run
    exits with a failure status.
    """

    terminal_result["status"] = "failed"
    terminal_result["errors"] = ["generate_hiring_brief: EvidenceVerificationError."]

    assert (
        cli.handle_terminal_result(
            terminal_result,
            THREAD_ID,
        )
        == 1
    )

    terminal_dependencies["export_retrieval_artifacts"].assert_called_once()

    terminal_dependencies["export_intelligence_artifacts"].assert_called_once()


def test_unfinished_analytics_is_not_success(
    terminal_dependencies,
    terminal_result,
):
    terminal_result["analytics_status"] = "running"

    assert (
        cli.handle_terminal_result(
            terminal_result,
            THREAD_ID,
        )
        == 1
    )


def test_missing_retrieval_statistics_is_not_success(
    terminal_dependencies,
    terminal_result,
):
    terminal_result.pop("retrieval_statistics")

    assert (
        cli.handle_terminal_result(
            terminal_result,
            THREAD_ID,
        )
        == 1
    )


def test_invalid_terminal_status(
    terminal_dependencies,
    terminal_result,
):
    terminal_result["status"] = "retrieving"

    assert (
        cli.handle_terminal_result(
            terminal_result,
            THREAD_ID,
        )
        == 1
    )


def test_intelligence_persisted_before_display(
    terminal_dependencies,
    terminal_result,
):
    events = []

    def export(*args, **kwargs):
        events.append("export")
        return Path("artifacts/analytics/test")

    def display(*args, **kwargs):
        events.append("display")

    terminal_dependencies["export_intelligence_artifacts"].side_effect = export

    terminal_dependencies["print_market_intelligence"].side_effect = display

    assert (
        cli.handle_terminal_result(
            terminal_result,
            THREAD_ID,
        )
        == 0
    )

    assert events == ["export", "display"]
