"""Task-specific model allocation tests (hybrid specialization)."""

import pytest

from talent_scout.config import Settings
from talent_scout.providers.llm import (
    create_llm,
    create_relevance_llm,
    create_skill_llm,
    create_synthesis_llm,
)

ORCHESTRATION_MODEL = "openai/gpt-oss-120b"

RELEVANCE_MODEL = "openai/gpt-oss-20b"

CANDIDATE_MODEL = "qwen/qwen3.8-27b"


def legacy_settings() -> Settings:
    # Optional model fields are explicitly empty so the
    # inheritance contract under test cannot be overridden by the
    # developer's local .env values.
    return Settings(
        groq_api_key="test-key",
        groq_model=ORCHESTRATION_MODEL,
        relevance_model=RELEVANCE_MODEL,
        skill_model="",
        synthesis_model="",
    )


def hybrid_settings() -> Settings:
    return Settings(
        groq_api_key="test-key",
        groq_model=ORCHESTRATION_MODEL,
        relevance_model=CANDIDATE_MODEL,
        skill_model=RELEVANCE_MODEL,
        synthesis_model=ORCHESTRATION_MODEL,
    )


def test_legacy_configuration_resolves_existing_allocation():
    settings = legacy_settings()

    assert settings.resolved_relevance_model() == RELEVANCE_MODEL

    # Legacy deployments reused the relevance model for skill
    # extraction and the orchestration model for report synthesis.
    assert settings.resolved_skill_model() == RELEVANCE_MODEL

    assert settings.resolved_synthesis_model() == ORCHESTRATION_MODEL


def test_legacy_effective_model_allocation_matches_history():
    assert legacy_settings().effective_model_allocation() == {
        "orchestration": ORCHESTRATION_MODEL,
        "relevance": RELEVANCE_MODEL,
        "skills": RELEVANCE_MODEL,
        "synthesis": ORCHESTRATION_MODEL,
    }


def test_hybrid_profile_resolves_each_task():
    settings = hybrid_settings()

    assert settings.resolved_relevance_model() == CANDIDATE_MODEL
    assert settings.resolved_skill_model() == RELEVANCE_MODEL
    assert settings.resolved_synthesis_model() == ORCHESTRATION_MODEL


def test_partial_skill_override_leaves_synthesis_with_orchestration():
    settings = Settings(
        groq_api_key="test-key",
        groq_model=ORCHESTRATION_MODEL,
        relevance_model=CANDIDATE_MODEL,
        skill_model=RELEVANCE_MODEL,
        synthesis_model="",
    )

    assert settings.resolved_skill_model() == RELEVANCE_MODEL

    assert settings.resolved_synthesis_model() == ORCHESTRATION_MODEL


def test_explicit_synthesis_override_wins_over_inheritance():
    settings = Settings(
        groq_api_key="test-key",
        groq_model=ORCHESTRATION_MODEL,
        relevance_model=CANDIDATE_MODEL,
        skill_model="",
        synthesis_model=RELEVANCE_MODEL,
    )

    assert settings.resolved_synthesis_model() == RELEVANCE_MODEL

    assert settings.effective_model_allocation()["synthesis"] == (RELEVANCE_MODEL)


def test_synthesis_never_inherits_relevance_model():
    # The required inheritance contract: relevance inherits
    # orchestration, skills inherit resolved relevance, synthesis
    # inherits orchestration -- never relevance -- with empty
    # optional settings and distinct primary/relevance identifiers.
    settings = Settings(
        groq_api_key="test-key",
        groq_model="acme/orchestrator-x",
        relevance_model="acme/analyser-y",
        skill_model="",
        synthesis_model="",
    )

    assert settings.resolved_relevance_model() == "acme/analyser-y"
    assert settings.resolved_skill_model() == "acme/analyser-y"
    assert settings.resolved_synthesis_model() == "acme/orchestrator-x"

    allocation = settings.effective_model_allocation()

    assert allocation == {
        "orchestration": "acme/orchestrator-x",
        "relevance": "acme/analyser-y",
        "skills": "acme/analyser-y",
        "synthesis": "acme/orchestrator-x",
    }

    # Actual provider construction follows the same contract.
    assert create_llm(settings).model_name == "acme/orchestrator-x"
    assert create_relevance_llm(settings).model_name == "acme/analyser-y"
    assert create_skill_llm(settings).model_name == "acme/analyser-y"
    assert create_synthesis_llm(settings).model_name == "acme/orchestrator-x"


def test_legacy_registry_shares_orchestration_and_synthesis_quota():
    # Legacy allocation: synthesis resolves to the orchestration
    # model, so both tasks must share one admission controller;
    # relevance and skills share a second.
    from talent_scout.processing.inference_controller import (
        ModelControllerRegistry,
    )

    settings = legacy_settings()
    registry = ModelControllerRegistry(settings)

    analytical = registry.controller_for(
        settings.resolved_relevance_model(),
    )

    # Relevance and skills resolve to the same model: one shared
    # admission controller.
    assert (
        registry.controller_for(
            settings.resolved_skill_model(),
        )
        is analytical
    )

    # Synthesis resolves to the orchestration model: a distinct
    # controller from the analytical pair, but one shared by both
    # orchestration and synthesis tasks.
    orchestration = registry.controller_for(
        settings.resolved_synthesis_model(),
    )

    assert orchestration is not analytical

    assert (
        registry.controller_for(
            settings.groq_model,
        )
        is orchestration
    )


def test_effective_model_allocation_contains_no_credentials():
    allocation = hybrid_settings().effective_model_allocation()

    assert set(allocation) == {
        "orchestration",
        "relevance",
        "skills",
        "synthesis",
    }

    assert "test-key" not in str(allocation)


def test_invalid_empty_orchestration_model_rejected():
    settings = Settings(
        groq_api_key="test-key",
        groq_model="   ",
        relevance_model=RELEVANCE_MODEL,
    )

    with pytest.raises(ValueError, match="GROQ_MODEL is missing."):
        settings.validate_llm_credentials()


def test_invalid_resolved_model_rejected(monkeypatch):
    # The resolved-allocation loop is defense in depth: even when
    # base configuration looks non-empty, an empty resolved model
    # must be rejected.
    settings = Settings(
        groq_api_key="test-key",
        groq_model=ORCHESTRATION_MODEL,
        relevance_model=RELEVANCE_MODEL,
    )

    monkeypatch.setattr(
        Settings,
        "resolved_relevance_model",
        lambda self: "  ",
    )

    with pytest.raises(ValueError, match="Resolved model for relevance"):
        settings.validate_llm_credentials()


def test_valid_hybrid_profile_passes_validation():
    hybrid_settings().validate_llm_credentials()


def test_provider_factories_resolve_task_models():
    settings = hybrid_settings()

    assert create_llm(settings).model_name == ORCHESTRATION_MODEL
    assert create_relevance_llm(settings).model_name == CANDIDATE_MODEL
    assert create_skill_llm(settings).model_name == RELEVANCE_MODEL
    assert create_synthesis_llm(settings).model_name == ORCHESTRATION_MODEL


def test_provider_factories_preserve_retry_policy():
    settings = hybrid_settings()

    assert create_llm(settings).max_retries == settings.llm_max_retries

    for factory in (
        create_relevance_llm,
        create_skill_llm,
        create_synthesis_llm,
    ):
        assert factory(settings).max_retries == 0
