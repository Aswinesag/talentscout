from __future__ import annotations

import re
import unicodedata

from talent_scout.analytics.skill_quality import (
    skill_rejection_reason,
)
from talent_scout.analytics.skill_registry import (
    normalize_skill_key,
    resolve_skill,
    skill_aliases,
)
from talent_scout.schemas.posting import JobPosting
from talent_scout.schemas.skills import (
    PostingSkillAssessment,
    PostingSkillExtraction,
    VerifiedSkill,
)

REQUIREMENT_PRIORITY = {
    "mentioned": 0,
    "preferred": 1,
    "required": 2,
}


REQUIRED_CONTEXT = re.compile(
    r"\b(?:"
    r"required|mandatory|essential|must have|"
    r"must possess|minimum qualifications?|"
    r"minimum requirements?"
    r")\b",
    re.IGNORECASE,
)


PREFERRED_CONTEXT = re.compile(
    r"\b(?:"
    r"preferred|desirable|advantageous|"
    r"nice to have|a plus|bonus|optional"
    r")\b",
    re.IGNORECASE,
)


def normalize_evidence(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    value = value.casefold()

    return re.sub(r"\s+", " ", value).strip()


def contains_skill(
    text: str,
    skill_name: str,
) -> bool:
    normalized = normalize_evidence(text)

    for alias in skill_aliases(skill_name):
        alias = normalize_evidence(alias)

        if not alias:
            continue

        pattern = r"(?<![\w+#])" + re.escape(alias) + r"(?![\w+#])"

        if re.search(pattern, normalized):
            return True

    return False


def contains_explicit_exclusion(
    evidence: str,
    skill_name: str,
) -> bool:
    normalized = normalize_evidence(evidence)

    for alias in skill_aliases(skill_name):
        alias = normalize_evidence(alias)

        if not alias:
            continue

        escaped = re.escape(alias)

        skill = r"(?<![\w+#])" + escaped + r"(?![\w+#])"

        patterns = (
            skill
            + r"\s+(?:experience\s+)?"
            + r"(?:is\s+)?not\s+(?:required|necessary)",
            r"\bno\s+"
            + skill
            + r"\s+(?:experience\s+)?"
            + r"(?:is\s+)?(?:required|needed|necessary)",
            r"\b(?:without|no need for)\s+" + skill + r"(?:\s+experience)?",
        )

        if any(re.search(pattern, normalized) for pattern in patterns):
            return True

    return False


def validate_requirement_level(
    level: str,
    evidence: str,
) -> str:
    normalized = normalize_evidence(evidence)

    if level == "required":
        if not REQUIRED_CONTEXT.search(normalized):
            return "mentioned"

    if level == "preferred":
        if not PREFERRED_CONTEXT.search(normalized):
            return "mentioned"

    return level


def verify_posting_skills(
    posting: JobPosting,
    extraction: PostingSkillExtraction,
) -> PostingSkillAssessment:
    if posting.posting_id != extraction.posting_id:
        raise ValueError("Posting ID mismatch.")

    source = normalize_evidence(f"{posting.title}\n{posting.description or ''}")

    verified: dict[str, VerifiedSkill] = {}
    rejected = 0

    for mention in extraction.skills:
        evidence = normalize_evidence(mention.evidence)

        # 1. Verify source provenance.
        if not evidence or evidence not in source:
            rejected += 1
            continue

        # 2. Verify skill or alias occurrence.
        if not contains_skill(
            mention.evidence,
            mention.name,
        ):
            rejected += 1
            continue

        # 3. Reject clearly unsuitable competency labels.
        if (
            skill_rejection_reason(
                mention.name,
                mention.evidence,
            )
            is not None
        ):
            rejected += 1
            continue

        # 4. Reject explicitly excluded skills.
        if contains_explicit_exclusion(
            mention.evidence,
            mention.name,
        ):
            rejected += 1
            continue

        # 5. Resolve canonical aliases.
        definition = resolve_skill(
            mention.name,
            mention.category,
        )

        # 6. Prevent unsupported requirement escalation.
        requirement_level = validate_requirement_level(
            mention.requirement_level,
            mention.evidence,
        )

        candidate = VerifiedSkill(
            canonical_name=definition.name,
            original_name=mention.name,
            category=definition.category,
            requirement_level=requirement_level,
            evidence=mention.evidence,
        )

        key = normalize_skill_key(candidate.canonical_name)

        previous = verified.get(key)

        # 7. Count each canonical skill once per posting.
        if previous is None:
            verified[key] = candidate
            continue

        if (
            REQUIREMENT_PRIORITY[candidate.requirement_level]
            > REQUIREMENT_PRIORITY[previous.requirement_level]
        ):
            verified[key] = candidate

    return PostingSkillAssessment(
        posting_id=posting.posting_id,
        execution_status="completed",
        skills=sorted(
            verified.values(),
            key=lambda item: item.canonical_name.casefold(),
        ),
        rejected_mentions=rejected,
    )
