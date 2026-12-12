from talent_scout.schemas.relevance import (
    ConstraintAssessment,
    MatchStatus,
    PostingAssessment,
    RelevanceVerdict,
)
from talent_scout.schemas.retrieval import RelevanceDecision
from talent_scout.schemas.search import SearchPlan

POLICY_VERSION = "2.1"


def resolve_statuses(
    statuses: list[MatchStatus],
) -> RelevanceVerdict:
    """Resolve mandatory constraints deterministically."""

    if "mismatch" in statuses:
        return "irrelevant"

    if any(status in {"unknown", "not_applicable"} for status in statuses):
        return "uncertain"

    if statuses and all(status == "match" for status in statuses):
        return "relevant"

    return "uncertain"


def requirement_key(value: str) -> str:
    return " ".join(value.casefold().split())


def is_optional_requirement(value: str) -> bool:
    normalized = requirement_key(value)

    return any(
        marker in normalized
        for marker in (
            "preferred",
            "nice to have",
            "nice-to-have",
            "desirable",
            "optional",
            "bonus skill",
        )
    )


def resolve_assessment(
    assessment: PostingAssessment,
    plan: SearchPlan,
) -> RelevanceDecision:
    occupational_constraints = {
        "occupation": assessment.occupation,
        "geography": assessment.geography,
        "active_vacancy": assessment.active_vacancy,
    }

    if plan.seniority:
        occupational_constraints["seniority"] = assessment.seniority

    occupational_verdict = resolve_statuses(
        [constraint.status for constraint in occupational_constraints.values()]
    )

    exact_constraints = dict(occupational_constraints)

    if plan.work_mode:
        exact_constraints["work_mode"] = assessment.work_mode

    returned_requirements = {
        requirement_key(item.requirement): item.assessment
        for item in assessment.requirements
    }

    for requirement in plan.details:
        if is_optional_requirement(requirement):
            continue

        key = requirement_key(requirement)

        exact_constraints[f"requirement:{requirement}"] = returned_requirements.get(
            key,
            ConstraintAssessment(
                status="unknown",
                evidence="",
                reason="Requirement was not assessed.",
            ),
        )

    verdict = resolve_statuses(
        [constraint.status for constraint in exact_constraints.values()]
    )

    problems = [
        f"{name}: {constraint.reason}"
        for name, constraint in exact_constraints.items()
        if constraint.status != "match"
    ]

    reason = (
        "; ".join(problems)
        if problems
        else "All mandatory hiring constraints are supported."
    )

    return RelevanceDecision(
        posting_id=assessment.posting_id,
        verdict=verdict,
        occupational_verdict=occupational_verdict,
        reason=reason,
        assessment=assessment,
        policy_version=POLICY_VERSION,
    )
