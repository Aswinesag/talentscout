"""Compensation intelligence with explicit availability states.

Three states, all rendered honestly:

- distribution: quartile visualization for adequate samples.
- single: one observed annual midpoint, never a market range.
- unavailable: designed empty state; unavailable is never zero.

Salary data is provider-marked non-predicted only; employer
provenance is not independently verified. Currencies are never
combined.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from talent_scout.ui import presentation
from talent_scout.ui.theme import PALETTE
from talent_scout.ui.view_models import ReportViewModel

_PROVENANCE_NOTE = (
    "Salary figures use information marked as non-predicted by the data "
    "provider. Employer salary provenance is not independently verified; "
    "figures reflect advertised amounts in the retrieved sample only."
)


def _quartile_figure(vm: ReportViewModel) -> go.Figure | None:
    salary = vm.salary

    if salary.median is None:
        return None

    q1 = salary.first_quartile
    q3 = salary.third_quartile

    currency = salary.currency or ""

    figure = go.Figure()

    if q1 is not None and q3 is not None and q3 > q1:
        figure.add_trace(
            go.Box(
                x0="Annual midpoint distribution",
                q1=[q1],
                median=[salary.median],
                q3=[q3],
                marker_color=PALETTE["primary"],
                name="Quartiles",
            )
        )

        figure.update_layout(
            title=(
                f"Annual salary distribution ({currency}, "
                f"{salary.sample_size} observations)"
            ),
        )

    else:
        figure.add_trace(
            go.Bar(
                x=["Median annual midpoint"],
                y=[salary.median],
                marker_color=PALETTE["primary"],
                text=[f"{currency} {salary.median:,.0f}"],
                textposition="outside",
            )
        )

        figure.update_layout(
            title=f"Single observed annual midpoint ({currency})",
        )

    figure.update_layout(
        margin={"l": 10, "r": 30, "t": 50, "b": 10},
        height=320,
        yaxis_title=f"Annual salary ({currency})",
        xaxis_title=None,
        plot_bgcolor=PALETTE["surface"],
        paper_bgcolor=PALETTE["surface"],
        font={"color": PALETTE["text"], "size": 12},
    )

    figure.update_yaxes(
        gridcolor=PALETTE["border"],
        zerolinecolor=PALETTE["border"],
        tickformat="~s",
    )

    return figure


def render_compensation(vm: ReportViewModel) -> None:
    st.subheader("Compensation intelligence")

    disclosure = vm.disclosure

    if disclosure is not None:
        rate = disclosure.percentage

        rate_text = (
            f"{rate:.1f}%" if isinstance(rate, (int, float)) else "not available"
        )

        columns = st.columns(3)

        columns[0].metric("Non-predicted salary disclosure rate", rate_text)

        columns[1].metric(
            "Usable salary observations",
            str(disclosure.supporting_posting_count),
        )

        columns[2].metric(
            "Currency",
            vm.salary.currency or "Not available",
        )

        if disclosure.statement:
            st.caption(disclosure.statement)

    salary = vm.salary

    if salary.availability == "unavailable":
        # Human-readable explanation first; the verified catalog
        # statement stays available underneath.
        st.info(presentation.salary_unavailable_sentence())

        if salary.statement:
            st.caption(salary.statement)

        st.caption(
            "No compensation range is fabricated when usable salary "
            "evidence is absent. " + _PROVENANCE_NOTE
        )

        return

    if salary.availability == "single":
        if salary.median is not None:
            st.warning(
                presentation.single_salary_sentence(
                    salary.currency,
                    salary.median,
                )
            )

        else:
            st.warning(
                "Only one usable salary observation exists. It is a "
                "single observed data point, not a reliable market "
                "salary range."
            )

        currency = salary.currency or ""

        st.metric(
            "Single observed annual midpoint",
            f"{currency} {salary.median:,.0f}"
            if salary.median is not None
            else "Not available",
        )

        st.caption(_PROVENANCE_NOTE)

        return

    figure = _quartile_figure(vm)

    if figure is not None:
        st.plotly_chart(figure, width="stretch", key="ts_comp_fig")

    if salary.median is not None:
        q1 = salary.first_quartile
        q3 = salary.third_quartile

        st.write(
            f"Median: {salary.currency or ''} {salary.median:,.0f}"
            + (
                f" \u00b7 Q1: {salary.currency or ''} {q1:,.0f}"
                if q1 is not None
                else ""
            )
            + (
                f" \u00b7 Q3: {salary.currency or ''} {q3:,.0f}"
                if q3 is not None
                else ""
            )
        )

    if salary.confidence:
        st.write(f"**Confidence:** {salary.confidence}")

    for limitation in salary.limitations:
        st.caption(f"Limitation: {limitation}")

    st.caption(_PROVENANCE_NOTE)
