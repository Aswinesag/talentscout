"""Unit tests for the UI event queue."""

import threading

import pytest

from talent_scout.ui.events import (
    EVENT_FAILED,
    EVENT_STAGE,
    EVENT_STATE,
    EventQueue,
)


def test_events_preserve_emission_order_and_sequence():
    queue = EventQueue()

    queue.emit(EVENT_STAGE, stage="Retrieving postings")
    queue.emit(EVENT_STATE, postings=5)
    queue.emit(EVENT_STAGE, stage="Filtering relevance")

    events = queue.drain()

    assert [event.kind for event in events] == [
        EVENT_STAGE,
        EVENT_STATE,
        EVENT_STAGE,
    ]

    stage_payloads = [
        event.payload["stage"] for event in events if event.kind == EVENT_STAGE
    ]

    assert stage_payloads == [
        "Retrieving postings",
        "Filtering relevance",
    ]

    sequences = [event.sequence for event in events]

    assert sequences == sorted(sequences)

    assert len(set(sequences)) == len(sequences)


def test_drain_empties_queue():
    queue = EventQueue()

    queue.emit(EVENT_STATE, value=1)

    assert len(queue) == 1

    assert queue.drain()

    assert len(queue) == 0

    assert queue.drain() == []


def test_emit_after_close_raises():
    queue = EventQueue()

    queue.close()

    assert queue.closed

    with pytest.raises(RuntimeError):
        queue.emit(EVENT_STAGE, stage="x")


def test_drain_after_close_returns_remaining_events():
    queue = EventQueue()

    queue.emit(EVENT_FAILED, message="boom")

    queue.close()

    events = queue.drain()

    assert len(events) == 1

    assert events[0].payload["message"] == "boom"


def test_events_are_thread_safe_for_producers():
    queue = EventQueue()

    producers = [
        threading.Thread(
            target=lambda index=index: queue.emit(EVENT_STATE, producer=index)
        )
        for index in range(8)
    ]

    for producer in producers:
        producer.start()

    for producer in producers:
        producer.join()

    events = queue.drain()

    assert len(events) == 8

    sequences = sorted(event.sequence for event in events)

    assert len(set(sequences)) == 8
