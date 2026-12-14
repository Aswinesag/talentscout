"""Outlook verification: canonical conversion and mutation rejection.

The deterministic analytics engine is the sole authority for the
hiring outlook. These tests prove that the canonical conversion
is used by both assembly and verification, that every required
outlook field is protected, and that genuine inconsistencies are
rejected with a sanitized field-level diagnostic.
"""

import pytest
from test_zero_match_reporting import (
    THREAD_ID,
    build_context,
    build_state,
    completed_skill,
)

from talent_scout.analytics.aggregation import analyze_market
from talent_scout.analytics.intelligence import build_market_intelligence
from talent_scout.evidence.catalog import build_evidence_catalog
from talent_scout.evidence.verification import EvidenceVerificationError
from talent_scout.reporting.assembler import (
    generate_hiring_brief,
    outlook_to_brief,
)
from talent_scout.reporting.verification import (
    describe_outlook_mismatch,
    verify_hiring_brief,
)
from talent_scout.schemas.brief import HiringBrief


def make_intelligence(
    make_posting,
    reference_time,
    *,
    count=20,
    completed=20,
    failed=0,
    pending=0,
    coverage="sufficient",
):
    occupational = [make_posting(str(i)) for i in range(count)]

    context = build_context(
        reference_time,
        completed=completed,
        failed=failed,
        pending=pending,
        retained=count,
        coverage=coverage,
    )

    market = analyze_market(
        exact_postings=occupational,
        occupational_postings=occupational,
        context=context,
    )

    skills = [completed_skill(make_posting, i) for i in range(count)]

    return (
        build_market_intelligence(
            market,
            assessments=skills,
            minimum_postings=5,
            has_mandatory_constraints=False,
        ),
        occupational,
        skills,
    )


# ----------------------------------------------------------------------
# Canonical conversion
# ----------------------------------------------------------------------


def test_canonical_conversion_maps_every_field():
    from talent_scout.analytics.outlook import OutlookAssessment

    outlook = OutlookAssessment(
        outlook="Favourable",
        confidence="Medium",
        reason="Trusted analytics reason.",
        supporting_postings=7,
        methodology="Trusted methodology.",
        limitations=["Limitation A.", "Limitation B."],
    )

    converted = outlook_to_brief(outlook)

    assert converted.classification == "Favourable"
    assert converted.confidence == "Medium"
    assert converted.reason == "Trusted analytics reason."
    assert converted.supporting_posting_count == 7
    assert converted.methodology == "Trusted methodology."
    assert converted.limitations == ["Limitation A.", "Limitation B."]

    # The conversion must never mutate the trusted analytics object.
    assert outlook.supporting_postings == 7
    assert outlook.methodology == "Trusted methodology."
    assert outlook.limitations == ["Limitation A.", "Limitation B."]


def test_outlook_consistent_across_analytics_and_reporting(
    make_analytics_posting,
    analytics_reference_time,
):
    intelligence, occupational, skills = make_intelligence(
        make_analytics_posting,
        analytics_reference_time,
    )

    result = generate_hiring_brief(
        build_state(intelligence, occupational=occupational, skills=skills),
        THREAD_ID,
    )

    assert result["brief_status"] == "verified"

    assert result["hiring_brief"]["hiring_outlook"] == outlook_to_brief(
        intelligence.outlook
    ).model_dump(mode="json")


# ----------------------------------------------------------------------
# All three classifications stay reachable and consistent
# ----------------------------------------------------------------------


def test_all_three_classifications_convert_consistently(
    make_analytics_posting,
    analytics_reference_time,
):
    # Favourable: recent sample, several employers, moderate volume.
    from datetime import timedelta

    favourable_postings = [
        make_analytics_posting(
            str(i),
            company=f"Employer {i % 4}",
            created_at=analytics_reference_time - timedelta(days=1),
        )
        for i in range(10)
    ]

    context = build_context(
        analytics_reference_time,
        completed=10,
        retained=10,
        coverage="sufficient",
    )

    market = analyze_market(
        exact_postings=favourable_postings,
        occupational_postings=favourable_postings,
        context=context,
    )

    skills = [completed_skill(make_analytics_posting, str(i)) for i in range(10)]

    intelligence = build_market_intelligence(
        market,
        assessments=skills,
        minimum_postings=5,
        has_mandatory_constraints=False,
    )

    assert intelligence.outlook.outlook == "Favourable"

    converted = outlook_to_brief(intelligence.outlook)

    assert converted.classification == "Favourable"
    assert converted.confidence == intelligence.outlook.confidence
    assert (
        converted.supporting_posting_count == intelligence.outlook.supporting_postings
    )

    # Insufficient evidence: Competitive with Low confidence.
    sparse = make_intelligence(
        make_analytics_posting,
        analytics_reference_time,
        count=2,
        completed=2,
        coverage="limited",
    )[0]

    assert sparse.outlook.outlook == "Competitive"
    assert sparse.outlook.confidence == "Low"

    converted = outlook_to_brief(sparse.outlook)

    assert converted.classification == "Competitive"

    # Hard to fill: mandatory constraints with low exact-match fit.
    from talent_scout.analytics.outlook import classify_outlook

    hard_to_fill = classify_outlook(
        exact_count=5,
        occupational_count=40,
        unique_employers=4,
        recent_count=5,
        coverage="sufficient",
        minimum_postings=5,
        has_mandatory_constraints=True,
        confidence="Medium",
        employer_concentration=20.0,
        assessment_completeness=100.0,
    )

    assert hard_to_fill.outlook == "Hard to fill"

    converted = outlook_to_brief(hard_to_fill)

    assert converted.classification == "Hard to fill"
    assert converted.supporting_posting_count == hard_to_fill.supporting_postings


# ----------------------------------------------------------------------
# Mutation rejection with sanitized field-level diagnostics
# ----------------------------------------------------------------------


def _verified_result(make_posting, reference_time):
    intelligence, occupational, skills = make_intelligence(
        make_posting,
        reference_time,
    )

    state = build_state(intelligence, occupational=occupational, skills=skills)

    result = generate_hiring_brief(state, THREAD_ID)

    assert result["brief_status"] == "verified"

    catalog = build_evidence_catalog(intelligence)

    return result, catalog, intelligence, state


def _mutated_brief(result, mutation):
    payload = json_roundtrip(result["hiring_brief"])

    mutation(payload["hiring_outlook"])

    return HiringBrief.model_validate(payload)


def json_roundtrip(payload):
    import json

    return json.loads(json.dumps(payload))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("classification", "Hard to fill"),
        ("confidence", "High"),
        ("reason", "Fabricated reason."),
        ("supporting_posting_count", 99),
        ("methodology", "Fabricated methodology."),
    ],
)
def test_outlook_mutations_are_rejected_with_field_diagnostics(
    make_analytics_posting,
    analytics_reference_time,
    field,
    value,
):
    result, catalog, intelligence, state = _verified_result(
        make_analytics_posting,
        analytics_reference_time,
    )

    def mutate(outlook):
        outlook[field] = value

    brief = _mutated_brief(result, mutate)

    with pytest.raises(EvidenceVerificationError) as excinfo:
        verify_hiring_brief(brief, catalog, intelligence, state)

    message = str(excinfo.value)

    assert "Hiring outlook differs from trusted analytics" in message

    assert field in message


def test_limitations_mutation_is_rejected(
    make_analytics_posting,
    analytics_reference_time,
):
    result, catalog, intelligence, state = _verified_result(
        make_analytics_posting,
        analytics_reference_time,
    )

    def mutate(outlook):
        outlook["limitations"] = ["Dropped all real limitations."]

    brief = _mutated_brief(result, mutate)

    with pytest.raises(EvidenceVerificationError) as excinfo:
        verify_hiring_brief(brief, catalog, intelligence, state)

    assert "limitations" in str(excinfo.value)


def test_reordering_limitations_is_rejected(
    make_analytics_posting,
    analytics_reference_time,
):
    result, catalog, intelligence, state = _verified_result(
        make_analytics_posting,
        analytics_reference_time,
    )

    def mutate(outlook):
        outlook["limitations"] = list(reversed(outlook["limitations"]))

    brief = _mutated_brief(result, mutate)

    with pytest.raises(EvidenceVerificationError):
        verify_hiring_brief(brief, catalog, intelligence, state)


def test_mismatch_diagnostic_bounds_long_values():
    from talent_scout.analytics.outlook import OutlookAssessment

    trusted = OutlookAssessment(
        outlook="Competitive",
        confidence="Low",
        reason="x" * 200,
        supporting_postings=3,
    )

    actual = outlook_to_brief(trusted).model_copy(
        update={"supporting_posting_count": 4}
    )

    diagnostic = describe_outlook_mismatch(actual, outlook_to_brief(trusted))

    assert "supporting_posting_count" in diagnostic

    # Long engine-produced values stay bounded in the diagnostic.
    assert len(diagnostic) < 600


def test_unmodified_verified_brief_has_no_outlook_mismatch(
    make_analytics_posting,
    analytics_reference_time,
):
    result, catalog, intelligence, state = _verified_result(
        make_analytics_posting,
        analytics_reference_time,
    )

    brief = HiringBrief.model_validate(result["hiring_brief"])

    # The full verification passes; the outlook specifically is
    # the canonical conversion of the trusted analytics.
    verification = verify_hiring_brief(brief, catalog, intelligence, state)

    assert verification["outlook_verified"] is True


# ----------------------------------------------------------------------
# Canonical-representation comparison (live recurrence regression)
# ----------------------------------------------------------------------
#
# A live execution failed verification with "Hiring outlook differs
# from trusted analytics. No field-level difference was isolated."
# Pydantic model equality short-circuits on class identity and
# instance state, so two outlooks with identical canonical fields
# can compare unequal while every field value is equal. Verification
# therefore compares the canonical JSON representation (the same
# contract the evidence catalog already uses), and the diagnostic
# names raw values and types when instances diverge representationally.


def _subclass_outlook(outlook):
    """Rebuild an outlook under a distinct class object.

    Reproduces the live condition: identical canonical field
    values, a different model class identity, and therefore a
    pydantic model inequality invisible to field dumps.
    """

    subclass = type(
        "ReinstantiatedBriefOutlook",
        (type(outlook),),
        {},
    )

    return subclass.model_validate(outlook.model_dump(mode="json"))


def test_representationally_divergent_outlook_passes_verification(
    make_analytics_posting,
    analytics_reference_time,
):
    result, catalog, intelligence, state = _verified_result(
        make_analytics_posting,
        analytics_reference_time,
    )

    payload = json_roundtrip(result["hiring_brief"])

    brief = HiringBrief.model_validate(payload)

    # model_copy bypasses field validation, so the distinct class
    # object survives the update exactly as an in-process
    # representational divergence would.
    brief = brief.model_copy(
        update={
            "hiring_outlook": _subclass_outlook(brief.hiring_outlook),
        },
    )

    # Sanity-check the reproduction: the rebuilt outlook compares
    # unequal as a model while its canonical fields are identical.
    assert brief.hiring_outlook != outlook_to_brief(intelligence.outlook)
    assert brief.hiring_outlook.model_dump(mode="json") == outlook_to_brief(
        intelligence.outlook
    ).model_dump(mode="json")

    verification = verify_hiring_brief(brief, catalog, intelligence, state)

    assert verification["outlook_verified"] is True


def test_representational_divergence_is_named_by_diagnostic():
    from talent_scout.analytics.outlook import OutlookAssessment

    trusted = OutlookAssessment(
        outlook="Competitive",
        confidence="Low",
        reason="Engine reason.",
        supporting_postings=3,
    )

    actual = _subclass_outlook(outlook_to_brief(trusted))

    diagnostic = describe_outlook_mismatch(actual, outlook_to_brief(trusted))

    # The legacy diagnostic reported "No field-level difference was
    # isolated." here; the representational fallback names the
    # class-identity divergence explicitly.
    assert "No field-level difference" not in diagnostic

    assert "ReinstantiatedBriefOutlook" in diagnostic


def test_canonical_comparison_still_rejects_value_mutations(
    make_analytics_posting,
    analytics_reference_time,
):
    result, catalog, intelligence, state = _verified_result(
        make_analytics_posting,
        analytics_reference_time,
    )

    def mutate(outlook):
        outlook["classification"] = "Hard to fill"

    brief = _mutated_brief(result, mutate)

    with pytest.raises(EvidenceVerificationError) as excinfo:
        verify_hiring_brief(brief, catalog, intelligence, state)

    message = str(excinfo.value)

    assert "Hiring outlook differs from trusted analytics" in message
    assert "classification" in message
