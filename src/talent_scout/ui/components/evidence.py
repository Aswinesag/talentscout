"""Evidence explorer over the real EvidenceCatalog.

Every catalog metric is inspectable with methodology, confidence,
limitations and referenced posting IDs. Where normalized source
postings are available, safe source inspection links to validated
external URLs only; missing records stay explicit.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from talent_scout.ui import presentation
from talent_scout.ui.view_models import (
    ReportViewModel,
    resolve_metric,
)

_COHORT_LABELS = {
    "exact_match": "Exact match",
    "occupational": "Occupational",
}


def _selection_label(vm: ReportViewModel, evidence_id: str) -> str:
    """Meaningful description before the internal identifier."""

    metric = resolve_metric(vm, evidence_id)

    if metric is None:
        return evidence_id

    return f"{metric.label} ({evidence_id})"


def render_evidence(vm: ReportViewModel) -> None:
    st.subheader("Evidence explorer")

    if not vm.evidence_metrics:
        st.info("The evidence catalog contains no metrics for this run.")

        return

    st.caption(
        f"{len(vm.evidence_metrics)} verified evidence metrics. "
        "Every report claim resolves to these records."
    )

    frame = pd.DataFrame(
        [
            {
                "Evidence": metric.label,
                "Description": presentation.naturalize_statement(metric.statement),
                "Cohort": _COHORT_LABELS.get(metric.cohort, metric.cohort),
                "Postings": metric.supporting_posting_count,
                "Confidence": metric.confidence,
                "Evidence ID": metric.evidence_id,
            }
            for metric in vm.evidence_metrics
        ]
    )

    st.dataframe(
        frame,
        width="stretch",
        hide_index=True,
        key="ts_evidence_table",
    )

    for limitation in vm.catalog_limitations:
        st.caption(f"Catalog limitation: {limitation}")

    st.divider()

    selected_id = st.selectbox(
        "Inspect one evidence metric",
        options=[metric.evidence_id for metric in vm.evidence_metrics],
        format_func=lambda evidence_id: _selection_label(vm, evidence_id),
        key="ts_evidence_select",
    )

    metric = resolve_metric(vm, selected_id)

    if metric is None:
        st.error("The selected evidence reference is missing from the catalog.")

        return

    left, right = st.columns(2)

    with left:
        st.markdown(f"**{metric.label}**")

        st.write(presentation.naturalize_statement(metric.statement))

        if metric.value is not None:
            st.write(f"**Value:** {metric.value}")

        if isinstance(metric.percentage, (int, float)):
            st.write(f"**Share:** {metric.percentage:.1f}%")

        st.write(f"**Supporting postings:** {metric.supporting_posting_count}")

        st.write(f"**Denominator:** {metric.denominator}")

        if metric.currency:
            st.write(f"**Currency:** {metric.currency}")

    with right:
        st.write(f"**Confidence:** {metric.confidence}")

        if metric.methodology:
            st.caption(f"Methodology: {metric.methodology}")

        for limitation in metric.limitations:
            st.caption(f"Limitation: {limitation}")

    st.markdown(
        f"**Referenced posting IDs** ({len(metric.posting_ids)}): "
        + ", ".join(f"`{posting_id}`" for posting_id in metric.posting_ids)
    )

    _render_sources(vm, metric)


def _render_sources(vm: ReportViewModel, metric) -> None:
    referenced = [
        vm.sources[posting_id]
        for posting_id in metric.posting_ids
        if posting_id in vm.sources
    ]

    missing = len(metric.posting_ids) - len(referenced)

    if missing:
        st.caption(
            f"{missing} referenced posting(s) have no normalized source "
            "record available in this workspace; only the identifiers "
            "above are shown. No source records are fabricated."
        )

    if not referenced:
        return

    st.divider()

    st.markdown("**Referenced source postings**")

    for source in referenced:
        with st.expander(f"{source.title} \u2014 {source.company} ({source.location})"):
            st.write(f"**Posting ID:** `{source.posting_id}`")

            if source.url:
                st.markdown(f"[Open validated source URL]({source.url})")

            else:
                st.caption("No validated source URL is available for this posting.")

            if source.description:
                st.text(source.description)
