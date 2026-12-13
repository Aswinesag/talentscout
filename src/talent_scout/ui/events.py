"""Thread-safe execution events between the worker and the UI.

The worker thread emits events into a :class:`EventQueue`; the
Streamlit main thread consumes them and updates its own session
state. Worker threads never call Streamlit rendering APIs or
touch Streamlit session state.
"""

from __future__ import annotations

import itertools
import queue
import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExecutionEvent:
    """One immutable unit of execution progress."""

    kind: str
    sequence: int
    payload: dict[str, Any] = field(default_factory=dict)


class EventQueue:
    """Ordered, thread-safe execution event queue.

    Events are stamped with a monotonically increasing sequence
    number at enqueue time so consumers can detect ordering even
    after batching.
    """

    def __init__(self) -> None:
        self._queue: queue.Queue[ExecutionEvent] = queue.Queue()
        self._sequence = itertools.count(1)
        self._closed = False
        self._lock = threading.Lock()

    def emit(self, kind: str, **payload: Any) -> ExecutionEvent:
        with self._lock:
            if self._closed:
                raise RuntimeError("Event queue is closed.")

            event = ExecutionEvent(
                kind=kind,
                sequence=next(self._sequence),
                payload=payload,
            )

        self._queue.put(event)

        return event

    def drain(self) -> list[ExecutionEvent]:
        """Remove and return all currently queued events in order."""

        events = []

        while True:
            try:
                events.append(self._queue.get_nowait())

            except queue.Empty:
                break

        return events

    def close(self) -> None:
        with self._lock:
            self._closed = True

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def __len__(self) -> int:
        return self._queue.qsize()


# Event kinds emitted by the worker. Documented here so the
# consumer contract is explicit and testable.

EVENT_STAGE = "stage"
EVENT_STATE = "state"
EVENT_LOG = "log"
EVENT_INTERRUPT = "interrupt"
EVENT_COMPLETED = "completed"
EVENT_FAILED = "failed"
