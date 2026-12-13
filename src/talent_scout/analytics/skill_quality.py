from __future__ import annotations

import re
import unicodedata

from talent_scout.analytics.skill_registry import ALIAS_INDEX

VAGUE_LABELS = frozenset(
    {
        "performance",
        "compatibility",
        "quality",
        "efficiency",
        "experience",
        "expertise",
        "knowledge",
        "solutions",
        "services",
        "issues",
        "responsibilities",
        "requirements",
        "optimization",
        "improvements",
        "opportunities",
        "innovation",
        "best practices",
        "cross-service issues",
        "adoption playbooks",
        "migration guides",
        "capacity optimizations",
        "multi-tenant scale",
    }
)


TEAM_CONTEXT = re.compile(
    r"\b(?:team|department|division|business unit|group)\b",
    re.IGNORECASE,
)


# Non-actionable contextual phrases: personality adjectives,
# orientation slogans and business-process noise. These are
# neither technical competencies nor legitimate domain
# knowledge, so they are excluded from recommendations.
CONTEXTUAL_LABELS = frozenset(
    {
        "self-driven",
        "self driven",
        "self-starter",
        "self starter",
        "results-oriented",
        "results oriented",
        "detail-oriented",
        "detail oriented",
        "goal-oriented",
        "goal oriented",
        "data-driven",
        "data driven",
        "customer-focused",
        "customer focused",
        "team player",
        "fast-paced",
        "fast paced",
        "proactive",
        "dynamic",
        "motivated",
        "passionate",
        "curious",
        "flexible",
        "adaptable",
        "digital",
        "modern",
        "innovative",
        "strategic",
        "entrepreneurial",
        "hands-on",
    }
)


# Categories whose members are transferable across roles and
# therefore eligible for general screening recommendations.
# Domain knowledge remains valid evidence but is presented as
# a role-specific observation rather than a general screening
# requirement.
TRANSFERABLE_CATEGORIES = frozenset(
    {
        "technical",
        "tool",
        "methodology",
        "interpersonal",
        "certification",
    }
)


def classify_competency(
    name: str,
    evidence: str = "",
    declared_category: str | None = None,
) -> str:
    """Classify a skill label into its competency category.

    Returns one of the skill registry categories or the string
    ``"contextual"`` for non-actionable phrases. Domain-specific
    knowledge is preserved as ``"domain"`` evidence; it is not
    treated as a non-competency merely for being domain-bound.
    """

    label = normalize_label(name)

    if not label:
        return "contextual"

    if label in VAGUE_LABELS or label in CONTEXTUAL_LABELS:
        return "contextual"

    if len(label.split()) > 12:
        return "contextual"

    if declared_category == "contextual":
        return "contextual"

    if declared_category in {
        "technical",
        "tool",
        "domain",
        "interpersonal",
        "methodology",
        "certification",
    }:
        return declared_category

    # Heuristic fallbacks for labels without a declared
    # extraction category. Registry-known skills keep their
    # canonical category.
    definition = ALIAS_INDEX.get(label)

    if definition is not None:
        return definition.category

    if "certif" in label:
        return "certification"

    return "domain"


COMPETENCY_CONTEXT = re.compile(
    r"\b(?:"
    r"experience|proficien(?:t|cy)|knowledge|expertise|"
    r"familiarity|skills?|certified|certification|"
    r"hands-on|using|working with|developing|"
    r"implementing|configuring|administering|"
    r"operating|deploying|designing|"
    r"troubleshooting|managing"
    r")\b",
    re.IGNORECASE,
)


def normalize_label(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    value = value.casefold()

    return re.sub(r"\s+", " ", value).strip()


def skill_rejection_reason(
    name: str,
    evidence: str,
) -> str | None:
    label = normalize_label(name)
    context = normalize_label(evidence)

    if not label or not context:
        return "missing_skill_or_evidence"

    if label in VAGUE_LABELS:
        return "underspecified_or_noncompetency_label"

    if len(label) > 100:
        return "excessively_long_skill_label"

    if len(label.split()) > 12:
        return "sentence_like_skill_label"

    if TEAM_CONTEXT.search(context) and not COMPETENCY_CONTEXT.search(context):
        return "team_context_without_competency_evidence"

    return None


def is_meaningful_skill(
    name: str,
    evidence: str,
) -> bool:
    return (
        skill_rejection_reason(
            name,
            evidence,
        )
        is None
    )
