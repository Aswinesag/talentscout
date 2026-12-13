"""Offline reproduction of a failed reporting run.

Narrowly scoped diagnostic: rebuilds the reporting pipeline from
the validated research inputs persisted under
``artifacts/failed_runs/<thread_id>/reporting_inputs.json`` and
re-runs brief assembly and verification without any provider
calls. Prints only sanitized diagnostics: engine-produced
messages and bounded field-level verification differences.

If the persisted failed-run payload is an incomplete mid-flight
snapshot (older failures were captured before full input
persistence existed), the script falls back to the graph's own
preserved per-thread exports under ``artifacts/retrieval/<id>``
and ``artifacts/analytics/<id>``. Only data read from those
exports is used; nothing is synthesized.

Usage:

    uv run python scripts/reproduce_failed_report.py <thread_id> [artifact_root]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_optional(path: Path, default=None):
    if path.exists():
        return load(path)

    return default


def is_usable_reporting_input(inputs: dict) -> bool:
    """Check the payload carries the state reporting requires."""

    stats = inputs.get("retrieval_statistics")

    if not isinstance(stats, dict):
        return False

    if stats.get("raw_postings_received") is None:
        return False

    return bool(inputs.get("market_intelligence"))


def build_state(inputs: dict) -> dict:
    """Rebuild the graph state needed for reporting."""

    state = dict(inputs)

    state.setdefault("raw_request", "")

    state.setdefault("assumptions", [])

    state.setdefault("stage_timings", {})

    return state


def build_state_from_exports(artifact_root: Path, thread_id: str) -> dict | None:
    """Reconstruct state from the graph's preserved per-thread exports.

    ``artifacts/retrieval/<id>/`` and ``artifacts/analytics/<id>/``
    are written by the backend at failure time and contain the
    complete validated research inputs, including a full
    ``retrieval_statistics`` document.
    """

    retrieval = artifact_root / "retrieval" / thread_id

    analytics = artifact_root / "analytics" / thread_id

    if not retrieval.exists() or not analytics.exists():
        return None

    run_notes = load_optional(retrieval / "run_notes.json", {})

    statistics = load_optional(retrieval / "retrieval_statistics.json")

    if not statistics or statistics.get("raw_postings_received") is None:
        return None

    intelligence = load_optional(analytics / "market_intelligence.json")

    if not intelligence:
        return None

    return {
        "raw_request": run_notes.get("request", ""),
        "raw_postings": load_optional(retrieval / "raw_postings.json", []),
        "relevant_postings": load_optional(
            retrieval / "relevant_postings.json",
            [],
        ),
        "occupational_postings": load_optional(
            retrieval / "occupational_postings.json",
            [],
        ),
        "relevance_decisions": load_optional(
            retrieval / "relevance_decisions.json",
            [],
        ),
        "market_intelligence": intelligence,
        "skill_assessments": load_optional(
            analytics / "skill_assessments.json",
            [],
        ),
        "skill_inference_statistics": load_optional(
            analytics / "skill_inference_statistics.json",
            {},
        ),
        "search_plan": load_optional(retrieval / "search_plan.json", {}),
        "search_attempts": load_optional(
            retrieval / "search_attempts.json",
            [],
        ),
        "retrieval_statistics": statistics,
        "retrieval_warnings": run_notes.get("warnings", []),
        "assumptions": run_notes.get("assumptions", []),
        "clarification_history": run_notes.get("clarifications", []),
        "stage_timings": {},
    }


def main() -> int:
    if len(sys.argv) not in (2, 3):
        print(
            "Usage: uv run python scripts/reproduce_failed_report.py"
            " <thread_id> [artifact_root]"
        )

        return 2

    thread_id = sys.argv[1]

    artifact_root = Path(sys.argv[2]) if len(sys.argv) == 3 else ROOT / "artifacts"

    inputs_path = artifact_root / "failed_runs" / thread_id / ("reporting_inputs.json")

    state = None

    source = None

    if inputs_path.exists():
        inputs = load(inputs_path)

        if is_usable_reporting_input(inputs):
            state = build_state(inputs)

            source = inputs_path
        else:
            print(
                "Persisted failed-run payload is an incomplete"
                " mid-flight snapshot (reporting state keys are"
                " missing); falling back to the preserved"
                " per-thread retrieval and analytics exports."
            )

    if state is None:
        state = build_state_from_exports(artifact_root, thread_id)

        if state is None:
            print(f"No reproducible reporting inputs found for: {thread_id}")

            print(f"Checked: {inputs_path}")

            print(
                "Checked: "
                f"{artifact_root / 'retrieval' / thread_id} and"
                f" {artifact_root / 'analytics' / thread_id}"
            )

            return 1

        source = artifact_root / "retrieval" / thread_id

    print(f"Source: {source}")

    from talent_scout.reporting.assembler import generate_hiring_brief

    try:
        result = generate_hiring_brief(state, thread_id)

    except Exception as exc:  # noqa: BLE001 - diagnostic boundary
        print(f"Reproduced reporting failure: {type(exc).__name__}")

        print(str(exc)[:600])

        return 1

    print("Reporting succeeded on the persisted inputs.")

    print(
        "brief_status={brief_status} execution_status={execution_status}".format(
            **result
        )
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
