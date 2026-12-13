from __future__ import annotations

import html
import re

from talent_scout.schemas.brief import (
    BriefInsight,
    HiringBrief,
)


def safe_text(value: object) -> str:
    text = " ".join(str(value).split())

    text = html.escape(text, quote=False)

    return re.sub(
        r"([\\`*_{}\[\]()#+!|~])",
        r"\\\1",
        text,
    )


def render_insight(insight: BriefInsight) -> list[str]:
    return [
        f"- {safe_text(insight.statement)}",
        (
            f"  - Confidence: **{insight.confidence}**"
            f" | Supporting postings: "
            f"**{insight.supporting_posting_count}**"
            f" | Denominator: {insight.denominator}"
        ),
        (f"  - Evidence: `{safe_text(insight.evidence_id)}`"),
    ]


def render_markdown(brief: HiringBrief) -> str:
    notes = brief.run_notes
    outlook = brief.hiring_outlook

    lines = [
        "# TalentScout | Hiring Market Brief",
        "",
        f"## {safe_text(brief.role)}",
        "",
        (
            f"**Location:** {safe_text(brief.location)} "
            f"({safe_text(brief.country_code.upper())})"
        ),
        f"**Search window:** {notes.lookback_days} days",
        f"**Coverage:** {safe_text(notes.coverage)}",
        f"**Generated:** {brief.generated_at.isoformat()}",
        "",
        "---",
        "",
        "## Executive summary",
        "",
        " ".join(safe_text(sentence) for sentence in brief.narrative.executive_summary),
        "",
        "## Market snapshot",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Raw provider postings | {notes.raw_postings_received} |",
        f"| Retained unique postings | {notes.retained_postings} |",
        f"| Confirmed exact matches | {notes.relevant_postings} |",
        f"| Occupational matches | {notes.occupational_postings} |",
        f"| Completed relevance assessments | {notes.completed_assessments} |",
        f"| Failed relevance assessments | {notes.failed_assessments} |",
        f"| Pending relevance assessments | {notes.pending_assessments} |",
        "",
    ]

    sections = (
        (
            "Demand intelligence",
            brief.narrative.demand_insights,
        ),
        (
            "Compensation intelligence",
            brief.narrative.compensation_insights,
        ),
        (
            "Skills intelligence",
            brief.narrative.skill_insights,
        ),
    )

    for title, insights in sections:
        lines.extend(
            [
                f"## {title}",
                "",
            ]
        )

        for insight in insights:
            lines.extend(render_insight(insight))
            lines.append("")

    lines.extend(
        [
            "## Hiring recommendations",
            "",
        ]
    )

    for recommendation in brief.recommendations:
        title = recommendation.recommendation_type.replace(
            "_",
            " ",
        ).title()

        lines.extend(
            [
                f"### {title}",
                "",
                safe_text(recommendation.recommendation),
                "",
                f"**Rationale:** {safe_text(recommendation.rationale)}",
                "",
                f"**Confidence:** {recommendation.confidence}",
                "",
                (f"**Supporting postings:** {recommendation.supporting_posting_count}"),
                "",
                "**Evidence:** "
                + ", ".join(
                    f"`{safe_text(identifier)}`"
                    for identifier in recommendation.evidence_ids
                ),
                "",
            ]
        )

        for limitation in recommendation.limitations:
            lines.append(f"- {safe_text(limitation)}")

        lines.append("")

    lines.extend(
        [
            "## Hiring outlook",
            "",
            f"**{outlook.classification}**",
            "",
            safe_text(outlook.reason),
            "",
            f"**Confidence:** {outlook.confidence}",
            "",
            (f"**Supporting postings:** {outlook.supporting_posting_count}"),
            "",
            f"**Methodology:** {safe_text(outlook.methodology)}",
            "",
            "## Run notes",
            "",
            f"**Thread ID:** `{notes.thread_id}`",
            "",
            f"**Original request:** {safe_text(notes.original_request)}",
            "",
            f"**Search broadening attempts:** {notes.broadening_attempts}",
            "",
            (f"**Synthesis method:** {safe_text(brief.narrative.synthesis_method)}"),
            "",
            "### Clarifications",
            "",
        ]
    )

    if notes.clarifications:
        for index, clarification in enumerate(
            notes.clarifications,
            start=1,
        ):
            lines.extend(
                [
                    f"{index}. {safe_text(clarification.question)}",
                    f"   - Answer: {safe_text(clarification.answer)}",
                ]
            )
    else:
        lines.append("No clarification was required.")

    groups = (
        ("Assumptions", notes.assumptions),
        ("Warnings", notes.warnings),
        ("Limitations", brief.limitations),
    )

    for title, items in groups:
        lines.extend(
            [
                "",
                f"### {title}",
                "",
            ]
        )

        if items:
            lines.extend(f"- {safe_text(item)}" for item in items)
        else:
            lines.append("None recorded.")

    lines.extend(
        [
            "",
            "---",
            "",
            "Source: retrieved job postings and validated TalentScout analytics.",
            "",
        ]
    )

    return "\n".join(lines)
