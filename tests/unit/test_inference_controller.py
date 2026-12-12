from types import SimpleNamespace
from unittest.mock import Mock

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)

from talent_scout.config import Settings
from talent_scout.processing.inference_controller import (
    InferenceController,
)


def make_controller():
    settings = Settings()

    limiter = Mock()

    limiter.statistics.return_value = {
        "requests_admitted": 0,
        "estimated_tokens_reserved": 0,
    }

    return InferenceController(
        settings=settings,
        limiter=limiter,
    )


def test_request_estimation_includes_reserves():
    controller = make_controller()

    messages = [
        SystemMessage(content="System instructions"),
        HumanMessage(content="Posting data"),
    ]

    estimated = controller.estimate_request(messages)

    assert estimated > (
        controller.settings.relevance_schema_token_reserve
        + controller.settings.relevance_output_token_reserve
    )


def test_admission_reserves_estimated_tokens():
    controller = make_controller()

    messages = [
        HumanMessage(content="Posting data"),
    ]

    controller.acquire(messages)

    controller.limiter.acquire.assert_called_once_with(
        controller.estimate_request(messages)
    )


def test_provider_retry_after_preserved():
    controller = make_controller()

    error = SimpleNamespace(
        response=SimpleNamespace(
            headers={
                "retry-after": "180",
            }
        )
    )

    delay = controller.register_rate_limit(
        error,
        attempt=0,
    )

    assert delay == 180.0

    controller.limiter.defer.assert_called_once_with(180.0)


def test_missing_retry_after_uses_backoff():
    controller = make_controller()

    error = SimpleNamespace(response=None)

    delay = controller.register_rate_limit(
        error,
        attempt=0,
    )

    assert delay == 60.0


def test_success_accounting():
    controller = make_controller()

    controller.register_success()

    assert controller.statistics()["successful_requests"] == 1


def test_failure_accounting():
    controller = make_controller()

    controller.register_failure()

    assert controller.statistics()["failed_requests"] == 1


def test_rate_limit_accounting():
    controller = make_controller()

    controller.register_rate_limit(
        RuntimeError("Rate limited"),
        attempt=0,
    )

    assert controller.statistics()["rate_limit_events"] == 1
