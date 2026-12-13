"""Task-scoped inference telemetry tests (Phase 5.2C)."""

from types import SimpleNamespace

from langchain_core.messages import HumanMessage

from talent_scout.config import Settings
from talent_scout.processing.inference_controller import InferenceController
from talent_scout.processing.inference_policy import InferenceTask


def make_controller():
    return InferenceController(settings=Settings())


def test_stage_histograms_remain_isolated():
    controller = make_controller()

    controller.register_invocation(3, task=InferenceTask.RELEVANCE)
    controller.register_invocation(3, task=InferenceTask.RELEVANCE)
    controller.register_invocation(2, task=InferenceTask.SKILLS)

    relevance = controller.stage_statistics(InferenceTask.RELEVANCE)
    skills = controller.stage_statistics(InferenceTask.SKILLS)

    assert relevance["batch_size_distribution"] == {3: 2}
    assert skills["batch_size_distribution"] == {2: 1}

    # A skill-stage snapshot must never contain relevance
    # histogram entries.
    assert 3 not in skills["batch_size_distribution"]

    global_distribution = controller.statistics()["batch_size_distribution"]

    assert global_distribution == {2: 1, 3: 2}


def test_synthesis_usage_recorded_separately():
    controller = make_controller()

    messages = [HumanMessage(content="synthesis input")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.SYNTHESIS,
        posting_count=0,
    )

    controller.record_usage(
        reservation,
        SimpleNamespace(
            usage_metadata={
                "input_tokens": 900,
                "output_tokens": 300,
                "total_tokens": 1200,
            }
        ),
    )

    synthesis = controller.stage_statistics(InferenceTask.SYNTHESIS)
    relevance = controller.stage_statistics(InferenceTask.RELEVANCE)

    assert synthesis["actual_tokens_reported"] == 1200
    assert synthesis["reserved_tokens"] == reservation.tokens
    assert relevance["actual_tokens_reported"] == 0
    assert controller.actual_tokens_reported == 1200


def test_stage_totals_reconcile_with_global_totals():
    controller = make_controller()

    controller.register_invocation(2, task=InferenceTask.RELEVANCE)
    controller.register_invocation(2, task=InferenceTask.RELEVANCE)
    controller.register_invocation(2, task=InferenceTask.SKILLS)

    total_attempted = sum(
        controller.stage_statistics(task)["attempted_batches"]
        for task in (InferenceTask.RELEVANCE, InferenceTask.SKILLS)
    )

    statistics = controller.statistics()

    assert total_attempted == statistics["batch_count"] == 3

    assert statistics["logical_invocations"] == 3


def test_retry_attempts_distinguishable_from_planned_batches():
    controller = make_controller()

    controller.register_planned_batches(2, task=InferenceTask.RELEVANCE)

    controller.register_invocation(3, task=InferenceTask.RELEVANCE)
    controller.register_invocation(
        3,
        task=InferenceTask.RELEVANCE,
        is_retry=True,
    )

    relevance = controller.stage_statistics(InferenceTask.RELEVANCE)

    assert relevance["planned_batches"] == 2
    assert relevance["attempted_batches"] == 2
    assert relevance["logical_invocations"] == 2
    assert relevance["retry_invocations"] == 1
    assert relevance["successful_batches"] == 0


def test_missing_usage_remains_explicitly_unavailable():
    controller = make_controller()

    messages = [HumanMessage(content="payload")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=1,
    )

    controller.record_usage(reservation, SimpleNamespace())

    assert controller.requests_without_usage == 1
    assert controller.requests_with_usage == 0

    # Missing usage is never reported as measured zero
    # consumption.
    assert controller.actual_tokens_reported == 0

    relevance = controller.stage_statistics(InferenceTask.RELEVANCE)

    assert relevance["requests_without_usage"] == 1
    assert relevance["actual_tokens_reported"] == 0


def test_stage_timing_measurements_are_nonnegative():
    controller = make_controller()

    controller.register_stage_duration(0.25, task=InferenceTask.SKILLS)
    controller.register_invocation_duration(0.5, task=InferenceTask.SKILLS)

    skills = controller.stage_statistics(InferenceTask.SKILLS)

    assert skills["stage_wall_clock_seconds"] >= 0
    assert skills["provider_invocation_seconds"] == 0.5


def test_reservation_diagnostics_report_components():
    controller = make_controller()

    messages = [HumanMessage(content="payload")]

    controller.acquire(messages, task=InferenceTask.RELEVANCE, posting_count=2)

    diagnostic = controller.reservation_diagnostics[0]

    assert diagnostic["estimated_message_tokens"] > 0
    assert diagnostic["estimated_schema_tokens"] > 0
    assert diagnostic["estimated_output_tokens"] > 0
    assert diagnostic["total_reservation"] == (
        diagnostic["estimated_message_tokens"]
        + diagnostic["estimated_schema_tokens"]
        + diagnostic["estimated_output_tokens"]
    )
    assert diagnostic["actual_total_tokens"] is None
    assert diagnostic["reconciliation_mode"] == "conservative"
    assert diagnostic["admission_waiting_seconds"] >= 0
