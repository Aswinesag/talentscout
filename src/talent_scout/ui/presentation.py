"""Centralized human-language presentation layer.

Translates validated backend findings into natural professional
English for the workspace. Every function is pure: analytical
values, counts and evidence references are preserved verbatim,
no LLM calls are made, and no meaning is altered. Grammar
(singular/plural), country names, dates and status language are
centralized here so every report page communicates consistently.

Known mechanical statement patterns from historical artifacts are
conservatively corrected for display; the underlying verified
payloads are never modified.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from talent_scout.ui import session as session_module
from talent_scout.ui.theme import (
    execution_pill,
    status_pill,
)

# Common ISO 3166 alpha-2 codes for supported research regions.
COUNTRY_NAMES = {
    "us": "United States",
    "gb": "United Kingdom",
    "in": "India",
    "ca": "Canada",
    "au": "Australia",
    "de": "Germany",
    "fr": "France",
    "nl": "Netherlands",
    "ie": "Ireland",
    "es": "Spain",
    "it": "Italy",
    "sg": "Singapore",
    "nz": "New Zealand",
    "za": "South Africa",
    "ae": "United Arab Emirates",
}

_SMALL_NUMBER_WORDS = {
    0: "no",
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
    11: "eleven",
    12: "twelve",
}

#: Action-oriented headings for recommendation categories. The
#: Markdown renderer keeps its own copy of the canonical labels.
RECOMMENDATION_HEADINGS = {
    "title": "Choose an appropriate job title",
    "compensation": "Establish your compensation budget",
    "skills": "Define candidate screening requirements",
}

#: Plain-language execution stage descriptions, keyed by the
#: user-facing stage labels used across the workspace.
STAGE_DESCRIPTIONS = {
    "Assessing request": "Reviewing your hiring requirements.",
    "Awaiting clarification": (
        "We need a little more detail before the research can continue."
    ),
    "Planning search": "Preparing your search strategy.",
    "Retrieving postings": "Searching available job postings.",
    "Filtering relevance": "Assessing which postings match your request.",
    "Assessing coverage": ("Checking whether enough matching postings were found."),
    "Broadening search": ("Expanding the search window to find more postings."),
    "Analyzing market": "Analyzing compensation information.",
    "Extracting skills": "Identifying commonly requested competencies.",
    "Synthesizing brief": "Preparing and verifying your report.",
    "Complete": "Your research is complete.",
    "Limited": ("Your research finished, with some parts incomplete."),
    "Failed": (
        "Your research could not be completed. Preserved results "
        "remain available for inspection."
    ),
    "Cancelled": "Research was stopped before completion.",
}


def country_name(code: str | None) -> str:
    """Readable country name; unknown codes stay uppercase codes."""

    if not code:
        return "Unknown location"

    return COUNTRY_NAMES.get(code.strip().lower(), code.strip().upper())


def format_research_date(value: str | None) -> str:
    """Format an ISO timestamp as a readable long date.

    Unparseable values are returned unchanged rather than guessed.
    """

    if not value:
        return ""

    text = str(value).strip()

    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))

    except ValueError:
        return text

    return parsed.strftime("%d %B %Y")


def number_word(value: int) -> str:
    """Spelled-out word for small counts; digits beyond twelve."""

    if isinstance(value, bool) or not isinstance(value, int):
        return str(value)

    return _SMALL_NUMBER_WORDS.get(value, str(value))


def posting_phrase(count: int | None) -> str:
    """Singular/plural posting phrase with the count preserved."""

    if count is None:
        return "an unknown number of postings"

    if count == 0:
        return "no job postings"

    if count == 1:
        return "one job posting"

    return f"{count} job postings"


def posting_count_sentence(
    count: int | None,
    *,
    assessed: int | None = None,
) -> str:
    """Natural sentence for the confirmed exact-match count.

    ``assessed`` distinguishes a genuine zero-match finding from a
    run where no posting assessment could be completed at all.
    """

    if count is None:
        return (
            "The number of confirmed matching postings was not "
            "recorded for this research run."
        )

    if count == 0:
        if assessed == 0:
            return (
                "No job posting assessments could be completed, so "
                "no posting could be confirmed as matching your "
                "hiring requirements."
            )

        return (
            "None of the assessed job postings could be confirmed "
            "as matching your hiring requirements."
        )

    return (
        f"We identified {posting_phrase(count)} that matched your hiring requirements."
    )


def assessment_completeness_sentence(
    completed: int | None,
    total: int | None,
    matched: int | None = None,
) -> str | None:
    """Plain-language explanation of incomplete assessment coverage.

    Returns ``None`` when coverage is complete or unknown, so a
    warning is only shown when there is something to explain.
    ``matched``, when provided, folds the confirmed exact-match
    count into the same explanation so the recruiter reads one
    coherent statement instead of separate machine-like counts.
    """

    if not isinstance(completed, int) or not isinstance(total, int):
        return None

    if total <= 0 or completed >= total:
        return None

    if completed == 0:
        return (
            f"We could not complete any of the {total} job posting "
            "assessments. The available findings are verified, but "
            "additional research is needed before drawing broader "
            "conclusions."
        )

    sentence = (
        f"We completed {number_word(completed)} of the {total} job posting assessments"
    )

    if isinstance(matched, int) and matched > 0:
        sentence += (
            f" and identified {posting_phrase(matched)} that "
            "matched your hiring requirements"
        )

    sentence += (
        ". The available findings are verified, "
        "but additional research is needed before drawing broader "
        "conclusions."
    )

    return sentence


def salary_unavailable_sentence() -> str:
    """Human wording for zero usable salary observations."""

    return (
        "The available postings did not provide enough usable "
        "salary information to establish a reliable compensation "
        "benchmark."
    )


_OUTLOOK_SUMMARY_SENTENCES = {
    "Favourable": (
        "The observed posting activity points to a favourable hiring outlook."
    ),
    "Competitive": (
        "The observed posting activity points to a competitive hiring outlook."
    ),
    "Hard to fill": (
        "The observed posting evidence points to a hiring outlook "
        "that may be hard to fill."
    ),
}


def _salary_summary_sentence(salary) -> str:
    """One-sentence compensation reading for the composed summary."""

    if salary.availability == "distribution" and salary.sample_size:
        currency = f"{salary.currency} " if salary.currency else ""

        return (
            f"Salary information marked as non-predicted by the data "
            f"provider, from {number_word(salary.sample_size)} "
            f"posting{'s' if salary.sample_size != 1 else ''}, supports "
            f"a {currency}compensation benchmark."
        )

    if salary.availability == "single" and salary.median:
        return single_salary_sentence(salary.currency, salary.median)

    return salary_unavailable_sentence()


def _skill_summary_sentence(skills: list) -> str | None:
    """Precautionary wording when no actionable skill evidence exists."""

    if skills:
        return None

    return (
        "The assessed postings did not provide enough consistent "
        "skill evidence for firm screening requirements, so the "
        "skill guidance below is precautionary."
    )


def compose_executive_summary(vm) -> list[str]:
    """Compose the primary executive summary from validated values.

    Deterministic presentation only: every input is a verified
    analytical value and no LLM call is involved. The verified
    narrative payload keeps its original sentences for the
    structured JSON and the downloadable Markdown report.

    Distinguishes the four recruiter-relevant research outcomes:
    no assessments completed, assessments completed without a
    confirmed match, partial research with confirmed matches, and
    complete research with sufficient evidence.
    """

    retained = vm.run_notes.get("retained_postings")
    completed = vm.run_notes.get("completed_assessments")

    matched = vm.exact_demand_count

    if matched is None:
        matched = vm.run_notes.get("relevant_postings")

    if isinstance(retained, int) and retained == 0:
        return [
            (
                "No job postings could be retrieved and retained for "
                "this research request, so no market benchmarks "
                "could be established."
            )
        ]

    if not isinstance(completed, int) or not isinstance(retained, int):
        return []

    if retained <= 0:
        return []

    # Sentence 1: coverage combined with the confirmed-match finding.
    # With zero completed assessments no match can be confirmed, so
    # the zero-assessment wording always takes precedence.
    if completed == 0:
        return [
            (
                f"We could not complete any of the {retained} job "
                "posting assessments, so no posting could be "
                "confirmed as matching your hiring requirements."
            )
        ]

    if isinstance(matched, int) and matched > 0:
        if completed < retained:
            first = (
                f"We completed {number_word(completed)} of the "
                f"{retained} job posting assessments and identified "
                f"{posting_phrase(matched)} that matched your hiring "
                "requirements."
            )

        else:
            first = (
                f"We assessed {number_word(retained)} job postings "
                f"and identified {posting_phrase(matched)} that "
                "matched your hiring requirements."
            )

        sentences = [first, _salary_summary_sentence(vm.salary)]

        outlook_sentence = _OUTLOOK_SUMMARY_SENTENCES.get(
            vm.outlook.get("classification", "")
        )

        if outlook_sentence:
            # A low-confidence outlook is inconclusive; it must not
            # read as a definitive market finding.
            if str(vm.outlook.get("confidence", "")).strip().lower() == "low":
                outlook_sentence = (
                    outlook_sentence.rstrip(".")
                    + ", though the observed evidence is limited."
                )

            sentences.append(outlook_sentence)

        else:
            skill_sentence = _skill_summary_sentence(vm.skills)

            if skill_sentence:
                sentences.append(skill_sentence)

        return sentences[:3]

    if completed < retained:
        first = (
            f"We completed {number_word(completed)} of the "
            f"{retained} job posting assessments, but none could be "
            "confirmed as matching your hiring requirements."
        )

    else:
        first = (
            f"We assessed {number_word(retained)} job postings, but "
            "none could be confirmed as matching your hiring "
            "requirements."
        )

    return [
        first,
        (
            "There is insufficient evidence to establish reliable "
            "compensation or skill recommendations."
        ),
    ]


def single_salary_sentence(currency: str | None, median: float) -> str:
    """Human wording for exactly one usable salary observation."""

    # A non-positive midpoint is not a usable salary amount:
    # unavailable compensation must never render as a zero amount.
    if median <= 0:
        return salary_unavailable_sentence()

    currency = currency or ""

    return (
        f"Only one usable salary observation was available: an "
        f"advertised annual midpoint of {currency} {median:,.0f}. "
        "This is a single observation, not a reliable market "
        "salary range."
    )


def recommendation_heading(recommendation_type: str | None) -> str:
    """Action-oriented heading for a recommendation category."""

    if not recommendation_type:
        return "Recommended action"

    normalized = recommendation_type.strip().lower()

    heading = RECOMMENDATION_HEADINGS.get(normalized)

    if heading:
        return heading

    return normalized.replace("_", " ").capitalize()


def stage_description(stage: str | None) -> str:
    """Plain-language description for an execution stage."""

    if not stage:
        return ""

    return STAGE_DESCRIPTIONS.get(stage, "")


def configuration_rows(settings) -> dict[str, str]:
    """Effective research configuration for developer diagnostics.

    Credential values are never included; only operational
    parameters that shape a research run are exposed.
    """

    relevance_model = (getattr(settings, "relevance_model", "") or "").strip()

    rows = {
        "Search target postings": str(settings.search_target_postings),
        "Minimum relevant postings": str(settings.search_min_postings),
        "Maximum retained postings": str(settings.search_max_postings),
        "Retrieval tool-call budget": str(settings.search_max_tool_calls),
        "Relevance model": relevance_model or "Provider default",
        "Relevance model-call budget": str(settings.relevance_max_model_calls),
        "Relevance batch size": str(settings.relevance_batch_size),
        "Skill model-call budget": str(settings.skill_max_model_calls),
        "Provider waiting allowance": (f"{settings.relevance_max_wait_seconds:g}s"),
        "Primary model": str(settings.groq_model),
    }

    # Task-specific model allocation (hybrid specialization).
    # Legacy configurations resolve these to the existing
    # effective allocation, so the rows stay truthful in both
    # modes without exposing credentials.
    allocation = settings.effective_model_allocation()

    rows["Skill model"] = allocation["skills"]
    rows["Synthesis model"] = allocation["synthesis"]

    return rows


def coverage_label(coverage: str | None) -> str:
    """Readable research coverage description."""

    labels = {
        "target_met": "Search target met",
        "sufficient": "Sufficient coverage",
        "limited": "Limited coverage",
        "incomplete": "Incomplete coverage",
        "empty": "No matching postings found",
    }

    if not coverage:
        return "Coverage not recorded"

    return labels.get(coverage, coverage.replace("_", " ").capitalize())


def naturalize_statement(text: str) -> str:
    """Conservative grammar repair for historical artifact text.

    Historical artifacts contain statements such as "contains 1
    confirmed job postings". Only exact known patterns are
    corrected; verified values are never altered.
    """

    corrected = text

    replacements = {
        "1 confirmed job postings": "one confirmed job posting",
        "1 identified employers": "one identified employer",
        "1 usable salary observations": "one usable salary observation",
    }

    for pattern, replacement in replacements.items():
        corrected = corrected.replace(pattern, replacement)

    return corrected


def sidebar_status(session: session_module.UISession) -> list[str]:
    """Status pills derived from the complete session state.

    The sidebar must never contradict the main report: a visible
    report always produces a report status here, an active run
    produces an active-research status, and UNKNOWN is reserved
    for genuinely unavailable historical metadata.
    """

    if session.execution in {"running", "awaiting_clarification"}:
        stage = session.stage or "in progress"

        return [
            status_pill(
                f"RESEARCH ACTIVE \u2014 {stage.upper()}",
                kind="neutral",
            )
        ]

    if session.replay:
        pills = [status_pill("HISTORICAL RESEARCH", kind="neutral")]

        if session.execution_status in {None, "unknown"}:
            # The artifact predates execution-status metadata;
            # the uncertainty is preserved, never invented.
            pills.append(status_pill("STATUS NOT RECORDED", kind="neutral"))

        else:
            pills.append(execution_pill(session.execution_status))

        pills.append(_brief_verification_pill(session.result))

        return pills

    if session.result:
        pills: list[str] = []

        if session.execution_status:
            pills.append(execution_pill(session.execution_status))

        else:
            # A fresh live execution must always carry a status; a
            # missing one is surfaced without inventing metadata.
            pills.append(status_pill("STATUS NOT RECORDED", kind="warning"))

        pills.append(_brief_verification_pill(session.result))

        return pills

    if session.partial_research:
        return [status_pill("RESEARCH INCOMPLETE", kind="danger")]

    return [status_pill("NO REPORT LOADED", kind="neutral")]


def _brief_verification_pill(result: dict[str, Any]) -> str:
    """Report verification pill derived from the terminal result."""

    brief = result.get("hiring_brief") or {}

    verified = (
        result.get("brief_status") == "verified"
        or brief.get("brief_status") == "verified"
    )

    if verified:
        return status_pill("BRIEF VERIFIED", kind="success")

    return status_pill("BRIEF NOT VERIFIED", kind="danger")
