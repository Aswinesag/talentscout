"""Subprocess-level exit-code tests for the evaluation utility.

Exit-code contract (documented in the script docstring):

- ``0``: acceptance ``PASSED`` or ``PASSED_WITH_RECOVERY``.
- ``1``: acceptance ``FAILED`` or ``LIMITED``.
- ``2``: a genuine provider stopping condition halted the run.

All tests run offline: the CLI test is a real subprocess dry-run
with zero provider requests; the mapping tests execute the
production ``acceptance_exit_code`` and ``acceptance_verdict``
functions inside a fresh interpreter subprocess.
"""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

SCRIPT = REPO_ROOT / "scripts" / "evaluate_candidate_model.py"

FROZEN_THREAD = "e3dbd28b-036c-4e41-95ed-9d1ed64ffc99"

_LOAD_AND_CALL = """
import importlib.util
import sys

spec = importlib.util.spec_from_file_location(
    "evaluate_candidate_model", r"{script}"
)
module = importlib.util.module_from_spec(spec)
sys.modules.setdefault("evaluate_candidate_model", module)
spec.loader.exec_module(module)
"""


def passed_metrics(stage: str = "quality") -> dict:
    return {
        "stage": stage,
        "posting_count": 6,
        "relevance": {
            "completed": 6,
            "failed_ids": [],
            "pending_ids": [],
        },
        "inference": {
            "parsed_batches": 2,
            "schema_valid_batches": 2,
            "identity_mismatch_count": 0,
            "empty_response_batches": 0,
            "evidence_accepted": 18,
            "evidence_rejected": 0,
            "token_usage": {"total_tokens": 1000, "responses_reported": 2},
        },
        "skills": {"completed": 3, "expected": 3},
        "brief_verification": {},
        "execution_status": "complete",
        "invocation_accounting": {
            "failed_requests": 0,
            "http_attempts": 2,
            "successful_responses": 2,
            "planned_batches": 2,
        },
        "rate_limit_events": 0,
        "stopped_reason": None,
        "failure": None,
    }


def subprocess_exit_code(metrics_expr: str, verdict: str) -> int:
    """Run the production exit-code mapping in a fresh interpreter."""

    code = (
        _LOAD_AND_CALL.format(script=SCRIPT)
        + f"metrics = {metrics_expr}\n"
        + f"print(module.acceptance_exit_code(metrics, {verdict!r}, None))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr

    return int(result.stdout.strip())


def subprocess_verdict(metrics_expr: str, stage: str = "quality") -> str:
    """Compute the acceptance verdict in a fresh interpreter."""

    code = (
        _LOAD_AND_CALL.format(script=SCRIPT)
        + f"metrics = {metrics_expr}\n"
        + "verdict, failures = module.acceptance_verdict("
        + f"{stage!r}, metrics)\n"
        + "print(verdict)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr

    return result.stdout.strip()


def test_dry_run_cli_exits_zero_with_zero_provider_requests():
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--stage",
            "quality",
            "--thread-id",
            FROZEN_THREAD,
            "--model",
            "qwen/qwen3.8-27b",
            "--skill-model",
            "openai/gpt-oss-20b",
            "--synthesis-model",
            "openai/gpt-oss-120b",
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=180,
    )

    assert result.returncode == 0, result.stdout + result.stderr

    assert "Provider requests issued: 0 (dry-run)" in result.stdout


def test_passed_and_passed_with_recovery_exit_zero():
    metrics = passed_metrics()

    assert subprocess_exit_code(repr(metrics), "PASSED") == 0

    with_recovery = dict(metrics)

    with_recovery["invocation_accounting"] = {
        "failed_requests": 1,
        "http_attempts": 3,
        "successful_responses": 2,
        "planned_batches": 2,
    }

    assert subprocess_exit_code(repr(with_recovery), "PASSED_WITH_RECOVERY") == 0


def test_failed_and_limited_exit_one():
    metrics = passed_metrics()

    assert subprocess_exit_code(repr(metrics), "FAILED") == 1

    assert subprocess_exit_code(repr(metrics), "LIMITED") == 1


def test_provider_stopping_condition_exits_two():
    metrics = passed_metrics()

    metrics["stopped_reason"] = (
        "Provider cooldown exceeded the configured waiting allowance."
    )

    assert subprocess_exit_code(repr(metrics), "PASSED") == 2

    assert subprocess_exit_code(repr(metrics), "LIMITED") == 2


def test_recorded_failure_cannot_receive_passing_verdict():
    metrics = passed_metrics()

    assert subprocess_verdict(repr(metrics)) == "PASSED"

    failed = dict(metrics)

    failed["failure"] = "ValueError: export failed after assessment"

    assert subprocess_verdict(repr(failed)) == "FAILED"
