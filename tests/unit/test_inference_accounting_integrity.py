"""Inference accounting integrity tests (Phase 5E/E1).

Every admitted request must have exactly one accounting record;
the effective charge is never below known actual usage; missing
usage retains conservative accounting; duplicate finalization
cannot release capacity; expired reservations preserve
historical charges; and stage totals reconcile with per-request
diagnostics and global totals.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

from langchain_core.messages import HumanMessage

from talent_scout.config import Settings
from talent_scout.processing.inference_controller import InferenceController
from talent_scout.processing.inference_policy import InferenceTask
from talent_scout.processing.rate_limiter import RateLimiter


def usage_response(total: int) -> SimpleNamespace:
    return SimpleNamespace(
        usage_metadata={
            "input_tokens": total - 10,
            "output_tokens": 10,
            "total_tokens": total,
        }
    )


def make_controller(*, mode="conservative", margin=0.25, min_ratio=0.70):
    settings = Settings(
        inference_reconciliation_mode=mode,
        inference_reconciliation_margin=margin,
        inference_min_charge_ratio=min_ratio,
    )

    limiter = RateLimiter(
        tokens_per_minute=1_000_000,
        requests_per_minute=1_000,
        max_wait_seconds=1,
    )

    return InferenceController(settings=settings, limiter=limiter)


def diagnostic_for(controller, reservation):
    matches = [
        item
        for item in controller.reservation_diagnostics
        if item["total_reservation"] == reservation.tokens
        and item["posting_count"] == 2
    ]

    return matches


def test_diagnostic_identity_survives_same_size_reservations():
    controller = make_controller()

    messages = [HumanMessage(content="payload")]

    first = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    second = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    assert first.tokens == second.tokens

    controller.record_usage(first, usage_response(5_000))
    controller.record_usage(second, usage_response(7_000))

    diagnostics = diagnostic_for(controller, first)

    assert len(diagnostics) == 2

    assert sorted(item["actual_total_tokens"] for item in diagnostics) == [5_000, 7_000]

    assert controller.actual_tokens_reported == 12_000


def test_effective_charge_never_below_actual_conservative():
    controller = make_controller(mode="conservative")

    messages = [HumanMessage(content="payload")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    actual = reservation.tokens * 3

    controller.record_usage(reservation, usage_response(actual))

    assert controller.effective_token_charges >= actual


def test_effective_charge_never_below_actual_buffered():
    controller = make_controller(mode="buffered_actual")

    messages = [HumanMessage(content="payload")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    actual = reservation.tokens

    controller.record_usage(reservation, usage_response(actual))
    controller.authorize_reconciliation(reservation)

    diagnostics = diagnostic_for(controller, reservation)

    assert len(diagnostics) == 1

    charge = diagnostics[0]["effective_charge"]

    assert charge >= actual
    assert controller.effective_token_charges == charge


def test_missing_usage_retains_conservative_charge():
    controller = make_controller(mode="buffered_actual")

    messages = [HumanMessage(content="payload")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    controller.record_usage(reservation, SimpleNamespace())

    assert controller.requests_without_usage == 1
    assert controller.requests_with_usage == 0
    assert controller.actual_tokens_reported == 0

    controller.reject_reconciliation(reservation)

    diagnostics = diagnostic_for(controller, reservation)

    assert len(diagnostics) == 1
    assert diagnostics[0]["actual_total_tokens"] is None
    assert diagnostics[0]["effective_charge"] == reservation.tokens
    assert controller.effective_token_charges == reservation.tokens


def test_missing_usage_is_never_zero_consumption():
    controller = make_controller(mode="conservative")

    messages = [HumanMessage(content="payload")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    controller.record_usage(reservation, SimpleNamespace())
    controller.reject_reconciliation(reservation)

    diagnostics = diagnostic_for(controller, reservation)

    assert diagnostics[0]["actual_total_tokens"] is None
    assert diagnostics[0]["effective_charge"] == reservation.tokens
    assert controller.requests_without_usage == 1


def test_malformed_response_keeps_conservative_charge():
    controller = make_controller(mode="buffered_actual")

    messages = [HumanMessage(content="payload")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    controller.record_usage(reservation, usage_response(400))
    controller.reject_reconciliation(reservation)

    diagnostics = diagnostic_for(controller, reservation)

    assert diagnostics[0]["safety_fallback"] is True
    assert diagnostics[0]["effective_charge"] == max(
        reservation.tokens,
        400,
    )


def test_duplicate_finalization_charges_exactly_once():
    controller = make_controller(mode="buffered_actual")

    messages = [HumanMessage(content="payload")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    actual = 400

    controller.record_usage(reservation, usage_response(actual))

    effective = max(
        math.ceil(actual * 1.25),
        math.ceil(reservation.tokens * 0.70),
        actual,
    )

    assert controller.authorize_reconciliation(reservation) is True
    assert controller.authorize_reconciliation(reservation) is False

    assert controller.effective_token_charges == effective
    assert controller.reconciled_requests == 1


def test_expired_reservation_preserves_historical_charge():
    controller = make_controller(mode="buffered_actual")

    messages = [HumanMessage(content="payload")]

    reservation = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    controller.limiter._reservations.clear()

    controller.record_usage(reservation, usage_response(400))

    assert controller.authorize_reconciliation(reservation) is False

    diagnostics = diagnostic_for(controller, reservation)

    assert len(diagnostics) == 1

    charge = diagnostics[0]["effective_charge"]

    assert charge >= 400
    assert controller.effective_token_charges == charge
    assert controller.active_window_adjustments == 0


def test_stage_totals_reconcile_with_diagnostics():
    controller = make_controller(mode="conservative")

    messages = [HumanMessage(content="payload")]

    relevance = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    skills = controller.acquire(
        messages,
        task=InferenceTask.SKILLS,
        posting_count=1,
    )

    controller.record_usage(relevance, usage_response(5_000))
    controller.record_usage(skills, usage_response(6_000))

    for task in (InferenceTask.RELEVANCE, InferenceTask.SKILLS):
        stage = controller.stage_statistics(task)

        expected = sum(
            item["effective_charge"]
            for item in controller.reservation_diagnostics
            if item["task"] == stage["task"]
        )

        assert stage["effective_token_charge"] == expected

    assert controller.effective_token_charges == sum(
        item["effective_charge"] for item in controller.reservation_diagnostics
    )


def test_global_totals_reconcile_with_stage_totals():
    controller = make_controller(mode="conservative")

    messages = [HumanMessage(content="payload")]

    relevance = controller.acquire(
        messages,
        task=InferenceTask.RELEVANCE,
        posting_count=2,
    )

    skills = controller.acquire(
        messages,
        task=InferenceTask.SKILLS,
        posting_count=1,
    )

    controller.record_usage(relevance, usage_response(5_000))
    controller.record_usage(skills, usage_response(6_000))

    stage_total = sum(
        controller.stage_statistics(task)["effective_token_charge"]
        for task in (InferenceTask.RELEVANCE, InferenceTask.SKILLS)
    )

    statistics = controller.statistics()

    assert statistics["effective_token_charges"] == stage_total
    assert statistics["actual_tokens_reported"] == 11_000
    assert statistics["requests_with_usage"] == 2


def test_failed_requests_are_counted():
    controller = make_controller()

    controller.register_failure(task=InferenceTask.RELEVANCE)

    assert controller.failed_requests == 1
    assert controller.stage_statistics(InferenceTask.RELEVANCE)["failed_batches"] == 1


def test_every_admitted_request_has_one_diagnostic():
    controller = make_controller(mode="conservative")

    messages = [HumanMessage(content="payload")]

    for _ in range(3):
        reservation = controller.acquire(
            messages,
            task=InferenceTask.RELEVANCE,
            posting_count=1,
        )

        controller.record_usage(reservation, usage_response(3_000))

    assert len(controller.reservation_diagnostics) == 3

    assert controller.effective_token_charges == sum(
        item["effective_charge"] for item in controller.reservation_diagnostics
    )
