"""Executive overview: headline findings in recruiter language.

Information hierarchy: role and location, research period and
date, verification and coverage status, human-readable summary,
essential metrics, outlook, recommended approach, then evidence
and limitations. All values come from the validated report view
model; the presentation layer only changes how they are phrased.
"""

from __future__ import annotations

import streamlit as st

from talent_scout.ui import presentation
from talent_scout.ui.theme import (
    execution_pill,
    historical_pill,
    reading_column,
    status_pill,
    unverified_pill,
    verified_pill,
)
from talent_scout.ui.view_models import ReportViewModel, employer_distribution


def _employer_count(vm: ReportViewModel) -> str:
    counts = [
        metric.value for metric in vm.exact_demand if metric.kind == "employer_count"
    ]

    return str(counts[0]) if counts else "Not available"


def _assessment_counts(vm: ReportViewModel) -> tuple[int | None, int | None]:
    run_notes = vm.run_notes

    completed = run_notes.get("completed_assessments")
    retained = run_notes.get("retained_postings")

    completed = completed if isinstance(completed, int) else None
    retained = retained if isinstance(retained, int) else None

    return completed, retained


def _assessment_completeness(vm: ReportViewModel) -> str:
    completed, retained = _assessment_counts(vm)

    if completed is not None and retained:
        share = round(completed / retained * 100)

        return f"{completed} of {retained} ({share}%)"

    return "Not available"


def _status_pills(vm: ReportViewModel) -> list[str]:
    pills = [verified_pill() if vm.brief_verified else unverified_pill()]

    if vm.execution_status:
        pills.append(execution_pill(vm.execution_status))

    elif vm.historical:
        # Historical artifacts predate execution-status metadata;
        # the uncertainty is preserved, never presented as UNKNOWN
        # for a fresh run and never invented for an old one.
        pills.append(historical_pill())

    else:
        # A fresh live run with no recorded status is a defect:
        # surface it explicitly instead of showing success or
        # inventing an execution status.
        pills.append(status_pill("STATUS NOT RECORDED", kind="warning"))

    return pills


def render_overview(vm: ReportViewModel) -> None:
    # 1-2. Role, location, research period and date.
    st.header(vm.role)

    location_parts = [
        part
        for part in (vm.location, presentation.country_name(vm.country_code))
        if part
    ]

    st.markdown(
        f'<p class="ts-meta-line">{", ".join(location_parts)}</p>',
        unsafe_allow_html=True,
    )

    meta_bits = []

    lookback = vm.run_notes.get("lookback_days")

    if isinstance(lookback, int) and lookback > 0:
        meta_bits.append(f"Research period: last {lookback} days")

    if vm.generated_at:
        formatted = presentation.format_research_date(vm.generated_at)

        meta_bits.append(f"Report date: {formatted}")

    if meta_bits:
        st.markdown(
            f'<p class="ts-meta-line">{" \u00b7 ".join(meta_bits)}</p>',
            unsafe_allow_html=True,
        )

    # 3. Verification and research coverage status.
    for pill in _status_pills(vm):
        st.markdown(pill, unsafe_allow_html=True)

    st.caption(
        "Verification applies to the report content. The execution "
        "status separately records whether all analytics completed; "
        "a verified brief with incomplete extraction is a limited run."
    )

    if vm.execution_status == "limited":
        st.info(
            "Research completed with some limitations. The findings "
            "below are verified, but not every posting assessment "
            "finished; see the coverage note for details."
        )

    _render_coverage_warnings(vm)

    # 4. Human-readable executive summary.
    st.subheader("Executive summary")

    with reading_column():
        summary = vm.executive_summary

        if summary:
            # The composed summary already states the confirmed-match
            # finding in its first sentence; rendering the separate
            # match-count lead above it duplicated that finding. The
            # first summary sentence carries the lead styling instead.
            lead, *rest = summary

            st.markdown(
                f'<p class="ts-lead">{presentation.naturalize_statement(lead)}</p>',
                unsafe_allow_html=True,
            )

            for sentence in rest:
                st.markdown(presentation.naturalize_statement(sentence))

        else:
            st.markdown(
                f'<p class="ts-lead">'
                f"{presentation.posting_count_sentence(vm.exact_demand_count)}</p>",
                unsafe_allow_html=True,
            )

            st.info("The verified brief does not contain an executive summary.")

    # 5. Essential research metrics.
    columns = st.columns(4)

    cells = [
        (
            "Confirmed matching postings",
            str(vm.exact_demand_count)
            if vm.exact_demand_count is not None
            else "Not available",
        ),
        (
            "Occupational postings",
            str(vm.occupational_count)
            if vm.occupational_count is not None
            else "Not available",
        ),
        ("Distinct employers", _employer_count(vm)),
        ("Assessment coverage", _assessment_completeness(vm)),
    ]

    for column, (label, value) in zip(columns, cells, strict=True):
        column.metric(label, value)

    st.caption(
        "Exact-match and occupational cohorts are distinct: exact-match "
        "postings satisfy the full hiring request; occupational postings "
        "share the occupation but may relax secondary constraints. "
        "Counts describe the retrieved sample, not the entire market."
    )

    # 6. Hiring outlook and explanation.
    st.subheader("Hiring outlook")

    with reading_column():
        _render_outlook(vm)

    # 7. Recommended hiring approach.
    st.subheader("Recommended hiring approach")

    with reading_column():
        _render_recommended_approach(vm)

    # 8. Supporting evidence and limitations. The primary report
    # shows only the most material limitations; the full technical
    # list is preserved in Run Notes, the structured JSON and the
    # downloadable Markdown.
    if vm.limitations:
        with st.expander("Limitations recorded in the brief", expanded=False):
            for limitation in vm.primary_limitations:
                st.markdown(presentation.naturalize_statement(limitation))

            total = len(vm.consolidated_limitations)

            if total > len(vm.primary_limitations):
                st.caption(
                    f"Showing the {len(vm.primary_limitations)} most material of "
                    f"{total} recorded limitations. The complete methodology "
                    "list is available on the Run Notes page and in the "
                    "downloadable report."
                )

    employers = employer_distribution(vm)

    if employers:
        st.subheader("Leading employers in this sample")

        for row in employers[:5]:
            share = row.get("percentage")

            share_text = f" ({share:.1f}%)" if isinstance(share, (int, float)) else ""

            st.write(
                f"- {row['employer']}: {row['postings']} "
                f"posting{'' if row['postings'] == 1 else 's'}"
                f"{share_text} of {row['denominator']}"
            )

        st.caption(
            "Employer frequencies describe this sample only and do not "
            "measure market-wide employer share."
        )


def _render_coverage_warnings(vm: ReportViewModel) -> None:
    """Prominent plain-language coverage and completeness warnings."""

    completed, retained = _assessment_counts(vm)

    completeness = presentation.assessment_completeness_sentence(
        completed,
        retained,
        matched=vm.exact_demand_count,
    )

    if completeness:
        st.warning(completeness)

    if vm.exact_demand_count == 0:
        st.info(
            presentation.posting_count_sentence(
                0,
                assessed=completed,
            )
        )


def _render_outlook(vm: ReportViewModel) -> None:
    outlook = vm.outlook

    classification = outlook.get("classification", "Unavailable")

    confidence = outlook.get("confidence", "n/a")

    st.markdown(f"**{classification}** \u00b7 confidence: {confidence}")

    if outlook.get("reason"):
        st.write(outlook["reason"])

    if outlook.get("methodology"):
        with st.expander("How this outlook was determined", expanded=False):
            st.caption(outlook["methodology"])

    st.caption(
        "The outlook is a posting-based heuristic from the employer's "
        "perspective: it reflects observed hiring activity in the "
        "retrieved sample, not a direct measurement of candidate "
        "availability, applicant competition or time-to-fill, and not "
        "the entire market."
    )


def _render_recommended_approach(vm: ReportViewModel) -> None:
    if not vm.recommendations:
        st.info("The verified brief does not contain recommendations.")

        return

    for recommendation in vm.recommendations:
        heading = presentation.recommendation_heading(
            recommendation.get("recommendation_type")
        )

        st.markdown(f"**{heading}**")

        if recommendation.get("recommendation"):
            st.write(recommendation["recommendation"])

        supporting = recommendation.get("supporting_posting_count")

        evidence_note = (
            f"Based on {presentation.number_word(supporting)} supporting "
            f"posting{'' if supporting == 1 else 's'}"
            if isinstance(supporting, int)
            else "Supporting postings not recorded"
        )

        st.caption(
            f"{evidence_note} \u00b7 confidence: "
            f"{recommendation.get('confidence', 'n/a')}. Full rationale "
            "and evidence references are on the Recommendations page."
        )
