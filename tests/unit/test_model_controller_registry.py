"""Model-aware quota accounting tests (hybrid specialization)."""

import pytest
from langchain_core.messages import HumanMessage

from talent_scout.config import Settings
from talent_scout.processing.inference_controller import (
    ModelControllerRegistry,
)
from talent_scout.processing.inference_policy import InferenceTask
from talent_scout.processing.rate_limiter import (
    InferenceWaitExceeded,
    RateLimiter,
)

MODEL_A = "openai/gpt-oss-120b"

MODEL_B = "qwen/qwen3.8-27b"


def registry_settings() -> Settings:
    return Settings(
        groq_api_key="test-key",
        relevance_tokens_per_minute=8000,
        relevance_requests_per_minute=30,
        relevance_max_wait_seconds=5.0,
    )


def fake_usage_response(total: int):
    class _Response:
        usage_metadata = {
            "input_tokens": total - 1,
            "output_tokens": 1,
            "total_tokens": total,
        }

    return _Response()


class SteadyClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_same_model_tasks_share_one_controller():
    registry = ModelControllerRegistry(registry_settings())

    assert registry.controller_for(MODEL_A) is registry.controller_for(MODEL_A)


def test_different_models_share_one_admission_window():
    registry = ModelControllerRegistry(registry_settings())

    controller_a = registry.controller_for(MODEL_A)
    controller_b = registry.controller_for(MODEL_B)

    assert controller_a is not controller_b

    # Separate model IDs must never create independent admission
    # budgets: Groq organization-level limits cannot be safely
    # partitioned by model identifier.
    assert controller_a.limiter is controller_b.limiter


def test_controller_identity_carries_resolved_model():
    registry = ModelControllerRegistry(registry_settings())

    assert registry.controller_for(MODEL_B).model_name == MODEL_B


def test_empty_model_name_rejected():
    registry = ModelControllerRegistry(registry_settings())

    with pytest.raises(ValueError, match="cannot be empty"):
        registry.controller_for("   ")


def test_lazy_shared_limiter_is_created_once():
    registry = ModelControllerRegistry(registry_settings())

    first = registry.controller_for(MODEL_A)
    second = registry.controller_for(MODEL_B)

    assert first.limiter is second.limiter

    assert first.limiter.tokens_per_minute == 8000
    assert first.limiter.max_wait_seconds == 5.0


def test_model_cooldown_blocks_other_models():
    clock = SteadyClock()

    limiter = RateLimiter(
        tokens_per_minute=8000,
        requests_per_minute=30,
        max_wait_seconds=5.0,
        clock=clock,
        sleeper=clock.sleep,
    )

    registry = ModelControllerRegistry(registry_settings(), limiter)

    controller_a = registry.controller_for(MODEL_A)
    controller_b = registry.controller_for(MODEL_B)

    # A provider cooldown registered for one model conservatively
    # blocks the shared admission window for every model.
    controller_a.limiter.defer(600.0)

    with pytest.raises(InferenceWaitExceeded):
        controller_b.limiter.acquire(10)


def test_usage_attributed_to_serving_model():
    registry = ModelControllerRegistry(registry_settings())

    controller_a = registry.controller_for(MODEL_A)
    controller_b = registry.controller_for(MODEL_B)

    reservation_a = controller_a.acquire(
        [HumanMessage("assess posting")],
        task=InferenceTask.RELEVANCE,
    )

    controller_a.record_usage(reservation_a, fake_usage_response(150))

    reservation_b = controller_b.acquire(
        [HumanMessage("extract skills")],
        task=InferenceTask.SKILLS,
    )

    controller_b.record_usage(reservation_b, fake_usage_response(50))

    statistics = registry.statistics()

    assert set(statistics["models"]) == {MODEL_A, MODEL_B}

    assert statistics["models"][MODEL_A]["actual_tokens_reported"] == 150
    assert statistics["models"][MODEL_B]["actual_tokens_reported"] == 50

    assert statistics["totals"]["actual_tokens_reported"] == 200


def test_registry_telemetry_reconciles_without_double_counting():
    registry = ModelControllerRegistry(registry_settings())

    controller_a = registry.controller_for(MODEL_A)
    controller_b = registry.controller_for(MODEL_B)

    for controller, count in ((controller_a, 3), (controller_b, 2)):
        for _ in range(count):
            controller.register_invocation(1, task=InferenceTask.RELEVANCE)
            controller.register_success(task=InferenceTask.RELEVANCE)

    statistics = registry.statistics()

    assert statistics["totals"]["logical_invocations"] == 5
    assert statistics["totals"]["successful_requests"] == 5

    per_model_sum = sum(
        model["logical_invocations"] for model in statistics["models"].values()
    )

    assert per_model_sum == statistics["totals"]["logical_invocations"]


def test_unknown_quota_scope_is_conservative():
    statistics = ModelControllerRegistry(registry_settings()).statistics()

    assert statistics["quota_scope"] == "shared_organization_conservative"
