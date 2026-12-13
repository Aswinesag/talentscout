"""Probe: AppTest interaction with intake form, suggestions, fragment."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from streamlit.testing.v1 import AppTest

from talent_scout.ui import session as session_module
from talent_scout.ui.controller import WorkspaceController


class StubGraph:
    def __init__(self, payload):
        self._payload = payload

    def stream(self, graph_input, config, stream_mode=None):
        yield {"assess": {"raw_request": "Backend Developer in Austin, Texas"}}
        yield {"generate_hiring_brief": self._payload}


def make_payload():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

    import conftest

    build = conftest.make_ui_report.__wrapped__

    factory = build()

    return factory(execution_status="limited")


def main():
    payload = make_payload()

    at = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app.py", default_timeout=30
    )

    at.session_state["talentscout_controller"] = WorkspaceController(
        graph_factory=lambda: StubGraph(payload)
    )

    at.run()

    print("buttons:", [(b.label, b.key) for b in at.button])
    print("text_areas:", [(t.label, t.key, t.value) for t in at.text_area])
    print("forms:", len(at.form) if hasattr(at, "form") else "n/a")

    # Click the first example suggestion.
    target = next(
        (b for b in at.button if "Backend Developer" in (b.label or "")), None
    )

    if target is not None:
        target.set_value(True)
        at.run()

        print(
            "after suggestion text_areas:",
            [(t.key, repr(t.value)[:60]) for t in at.text_area],
        )

    # Submit the form: find submit button.
    submit = next(
        (b for b in at.button if "Start research" in (b.label or "")), None
    )

    print("submit found:", submit is not None)

    if submit is not None:
        submit.set_value(True)
        at.run()

        session = at.session_state[session_module.SESSION_KEY]

        print("after submit execution:", session.execution)
        print("controller worker:", at.session_state["talentscout_controller"].worker)

        # Wait for worker to finish, then rerun.
        time.sleep(1.0)

        at.run()

        session = at.session_state[session_module.SESSION_KEY]

        print("after rerun execution:", session.execution)
        print("execution_status:", session.execution_status)
        print("has result:", session.result is not None)

        sidebar_text = " ".join(
            b.value for b in at.sidebar.markdown if isinstance(b.value, str)
        )
        print("sidebar:", sidebar_text[:400])


main()
