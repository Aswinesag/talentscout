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
    return Settings(
        groq_api_key="test-key",
        groq_model=ORCHESTRATION_MODEL,
        relevance_model=RELEVANCE_MODEL,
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
    # extraction and report synthesis; unset overrides inherit it.
    assert settings.resolved_skill_model() == RELEVANCE_MODEL

    assert settings.resolved_synthesis_model() == RELEVANCE_MODEL


def test_legacy_effective_model_allocation_matches_history():
    assert legacy_settings().effective_model_allocation() == {
        "orchestration": ORCHESTRATION_MODEL,
        "relevance": RELEVANCE_MODEL,
        "skills": RELEVANCE_MODEL,
        "synthesis": RELEVANCE_MODEL,
    }


def test_hybrid_profile_resolves_each_task():
    settings = hybrid_settings()

    assert settings.resolved_relevance_model() == CANDIDATE_MODEL
    assert settings.resolved_skill_model() == RELEVANCE_MODEL
    assert settings.resolved_synthesis_model() == ORCHESTRATION_MODEL


def test_partial_skill_override_inherits_for_synthesis():
    settings = Settings(
        groq_api_key="test-key",
        groq_model=ORCHESTRATION_MODEL,
        relevance_model=CANDIDATE_MODEL,
        skill_model=RELEVANCE_MODEL,
    )

    assert settings.resolved_skill_model() == RELEVANCE_MODEL

    assert settings.resolved_synthesis_model() == CANDIDATE_MODEL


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
