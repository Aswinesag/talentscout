from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from talent_scout.evidence.verification import (
    EvidenceVerificationError,
)
from talent_scout.reporting import synthesis


@pytest.fixture
def environment(monkeypatch):
    catalog = Mock()
    intelligence = Mock()
    llm = Mock()

    structured = llm.with_structured_output.return_value

    selection = Mock()
    narrative = Mock()

    monkeypatch.setattr(
        synthesis,
        "verify_catalog_integrity",
        Mock(),
    )

    monkeypatch.setattr(
        synthesis,
        "build_synthesis_messages",
        Mock(return_value=[]),
    )

    monkeypatch.setattr(
        synthesis,
        "assemble_selection",
        Mock(return_value=selection),
    )

    monkeypatch.setattr(
        synthesis,
        "deterministic_selection",
        Mock(return_value=selection),
    )

    monkeypatch.setattr(
        synthesis,
        "build_verified_narrative",
        Mock(return_value=narrative),
    )

    structured.invoke.return_value = {
        "demand_evidence_ids": [],
        "skill_evidence_ids": [],
    }

    return SimpleNamespace(
        catalog=catalog,
        intelligence=intelligence,
        llm=llm,
        structured=structured,
    )


def test_successful_synthesis(environment):
    result = synthesis.synthesize_narrative(
        environment.catalog,
        environment.intelligence,
        environment.llm,
    )

    assert result.statistics["logical_invocations"] == 1
    assert not result.statistics["fallback_used"]


def test_one_bounded_semantic_repair(
    environment,
    monkeypatch,
):
    monkeypatch.setattr(
        synthesis,
        "assemble_selection",
        Mock(
            side_effect=[
                EvidenceVerificationError("Unknown evidence."),
                Mock(),
            ]
        ),
    )

    result = synthesis.synthesize_narrative(
        environment.catalog,
        environment.intelligence,
        environment.llm,
    )

    assert result.statistics["logical_invocations"] == 2
    assert result.statistics["repair_attempts"] == 1
    assert result.statistics["semantic_rejections"] == 1
    assert not result.statistics["fallback_used"]


def test_invalid_selections_fall_back(
    environment,
    monkeypatch,
):
    monkeypatch.setattr(
        synthesis,
        "assemble_selection",
        Mock(side_effect=EvidenceVerificationError("Invalid evidence.")),
    )

    result = synthesis.synthesize_narrative(
        environment.catalog,
        environment.intelligence,
        environment.llm,
    )

    assert result.statistics["logical_invocations"] == 2
    assert result.statistics["fallback_used"]


def test_malformed_output_falls_back(environment):
    environment.structured.invoke.return_value = {"invented_field": 123}

    result = synthesis.synthesize_narrative(
        environment.catalog,
        environment.intelligence,
        environment.llm,
    )

    assert result.statistics["logical_invocations"] == 2
    assert result.statistics["fallback_used"]


def test_offline_fallback(environment):
    result = synthesis.synthesize_narrative(
        environment.catalog,
        environment.intelligence,
        llm=None,
    )

    assert result.statistics["logical_invocations"] == 0
    assert result.statistics["fallback_used"]


def test_trusted_catalog_failure_is_not_hidden(
    environment,
    monkeypatch,
):
    monkeypatch.setattr(
        synthesis,
        "verify_catalog_integrity",
        Mock(side_effect=EvidenceVerificationError("Modified trusted catalog.")),
    )

    with pytest.raises(EvidenceVerificationError):
        synthesis.synthesize_narrative(
            environment.catalog,
            environment.intelligence,
            environment.llm,
        )

    environment.structured.invoke.assert_not_called()


def test_attempt_limit_enforced(environment):
    with pytest.raises(ValueError):
        synthesis.synthesize_narrative(
            environment.catalog,
            environment.intelligence,
            environment.llm,
            max_attempts=3,
        )
