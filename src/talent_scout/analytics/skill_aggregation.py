from __future__ import annotations

from collections import Counter, defaultdict

from talent_scout.analytics.skill_registry import (
    normalize_skill_key,
)
from talent_scout.schemas.skills import (
    PostingSkillAssessment,
    SkillFrequency,
    SkillsIntelligence,
)


def aggregate_skills(
    posting_ids: list[str],
    assessments: list[PostingSkillAssessment],
    cohort: str,
) -> SkillsIntelligence:
    if len(posting_ids) != len(set(posting_ids)):
        raise ValueError("Duplicate cohort posting IDs.")

    cohort_ids = set(posting_ids)

    assessment_map: dict[
        str,
        PostingSkillAssessment,
    ] = {}

    for assessment in assessments:
        if assessment.posting_id not in cohort_ids:
            continue

        if assessment.posting_id in assessment_map:
            raise ValueError("Duplicate skill assessment for posting.")

        assessment_map[assessment.posting_id] = assessment

    completed = 0
    failed = 0
    pending = 0
    rejected = 0

    groups = defaultdict(list)

    for posting_id in posting_ids:
        assessment = assessment_map.get(posting_id)

        if assessment is None:
            pending += 1
            continue

        if assessment.execution_status == "failed":
            failed += 1
            continue

        if assessment.execution_status == "pending":
            pending += 1
            continue

        completed += 1
        rejected += assessment.rejected_mentions

        for skill in assessment.skills:
            key = normalize_skill_key(skill.canonical_name)

            groups[key].append((posting_id, skill))

    frequencies: list[SkillFrequency] = []

    for records in groups.values():
        ids = sorted({posting_id for posting_id, _ in records})

        categories = Counter(skill.category for _, skill in records)

        names = Counter(skill.canonical_name for _, skill in records)

        levels = Counter(skill.requirement_level for _, skill in records)

        category = sorted(
            categories,
            key=lambda value: (
                -categories[value],
                value,
            ),
        )[0]

        canonical_name = sorted(
            names,
            key=lambda value: (
                -names[value],
                value.casefold(),
                value,
            ),
        )[0]

        count = len(ids)

        frequencies.append(
            SkillFrequency(
                canonical_name=canonical_name,
                category=category,
                posting_count=count,
                required_count=levels["required"],
                preferred_count=levels["preferred"],
                mentioned_count=levels["mentioned"],
                frequency_percentage=round(
                    100 * count / completed,
                    2,
                ),
                posting_ids=ids,
            )
        )

    frequencies.sort(
        key=lambda item: (
            -item.posting_count,
            -item.required_count,
            item.canonical_name.casefold(),
        )
    )

    total = len(posting_ids)

    coverage = round(100 * completed / total, 2) if total else 0.0

    limitations = [
        "Skill frequencies describe observed postings, not the entire labor market.",
        "Requirement levels are model-assisted interpretations.",
        "Unmentioned skills are not necessarily unnecessary.",
    ]

    if total == 0:
        limitations.append("No confirmed postings were available.")

    if failed or pending:
        limitations.append(
            "Skill extraction is incomplete. Frequencies use "
            "only successfully assessed postings."
        )

    if completed < 10:
        limitations.append(
            "Very small assessed sample; skill rankings may not be representative."
        )

    if rejected:
        limitations.append(f"{rejected} unsupported skill mentions were rejected.")

    return SkillsIntelligence(
        cohort=cohort,
        total_postings=total,
        completed_assessments=completed,
        failed_assessments=failed,
        pending_assessments=pending,
        extraction_coverage_percentage=coverage,
        unique_skills=len(frequencies),
        rejected_mentions=rejected,
        frequencies=frequencies,
        limitations=limitations,
    )
