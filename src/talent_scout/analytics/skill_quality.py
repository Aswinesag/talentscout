from __future__ import annotations

import re
import unicodedata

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
