from __future__ import annotations

from talent_scout.evidence.verification import (
    EvidenceVerificationError,
    verify_catalog_integrity,
    verify_narrative,
)
from talent_scout.reporting.assembler import (
    build_run_notes,
    outlook_to_brief,
)
from talent_scout.reporting.recommendations import (
    build_recommendations,
)
from talent_scout.schemas.brief import (
    BriefOutlook,
    EvidenceCatalog,
    HiringBrief,
)
from talent_scout.schemas.intelligence import MarketIntelligence

# The mismatch diagnostic names the differing fields with bounded
# values. All compared values are produced by the trusted
# analytics engine itself; no provider payloads, prompts or
# credentials can appear here.
_MISMATCH_VALUE_LIMIT = 80

_MISMATCH_FIELDS_LIMIT = 6


def _bounded(value) -> str:
    text = str(value)

    if len(text) > _MISMATCH_VALUE_LIMIT:
        text = text[:_MISMATCH_VALUE_LIMIT] + "..."

    return repr(text)


def describe_outlook_mismatch(
    actual: BriefOutlook,
    expected: BriefOutlook,
) -> str:
    """Sanitized field-level diagnostic for an outlook mismatch."""

    actual_values = actual.model_dump()

    expected_values = expected.model_dump()

    differences = [
        f"{field}: expected {_bounded(expected_values[field])}, "
        f"actual {_bounded(actual_values.get(field))}"
        for field in expected_values
        if actual_values.get(field) != expected_values[field]
    ]

    if not differences:
        return "No field-level difference was isolated."

    return "; ".join(differences[:_MISMATCH_FIELDS_LIMIT])


def verify_hiring_brief(
    brief: HiringBrief,
    catalog: EvidenceCatalog,
    intelligence: MarketIntelligence,
    state: dict,
) -> dict:
    verify_catalog_integrity(
        catalog,
        intelligence,
    )

    verify_narrative(
        brief.narrative,
        catalog,
    )

    if (
        brief.role != catalog.role
        or brief.location != catalog.location
        or brief.country_code != catalog.country_code
    ):
        raise EvidenceVerificationError(
            "Hiring brief context differs from the catalog."
        )

    expected_recommendations = build_recommendations(
        catalog,
        brief.narrative,
    )

    actual = [item.model_dump(mode="json") for item in brief.recommendations]

    expected = [item.model_dump(mode="json") for item in expected_recommendations]

    if actual != expected:
        raise EvidenceVerificationError(
            "Recommendations differ from verified evidence."
        )

    expected_outlook = outlook_to_brief(intelligence.outlook)

    if brief.hiring_outlook != expected_outlook:
        raise EvidenceVerificationError(
            "Hiring outlook differs from trusted analytics. "
            + describe_outlook_mismatch(
                brief.hiring_outlook,
                expected_outlook,
            )
        )

    expected_notes = build_run_notes(
        state,
        intelligence,
        brief.run_notes.thread_id,
    )

    if brief.run_notes != expected_notes:
        raise EvidenceVerificationError("Run notes differ from retrieval history.")

    required_limitations = set(catalog.limitations + intelligence.limitations)

    if not required_limitations.issubset(set(brief.limitations)):
        raise EvidenceVerificationError("Required analytical limitations were omitted.")

    return {
        "verified": True,
        "schema_version": brief.schema_version,
        "catalog_verified": True,
        "narrative_verified": True,
        "recommendations_verified": True,
        "outlook_verified": True,
        "run_notes_verified": True,
        "limitations_preserved": True,
        "synthesis_method": (brief.narrative.synthesis_method),
        "insight_count": (
            len(brief.narrative.demand_insights)
            + len(brief.narrative.compensation_insights)
            + len(brief.narrative.skill_insights)
        ),
        "recommendation_count": len(brief.recommendations),
    }
