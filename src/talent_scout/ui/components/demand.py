"""Demand intelligence: restrained Plotly visualizations.

Horizontal bars for categorical distributions with meaningful
denominators. Counts describe the retrieved analytical sample,
never total market vacancies.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from talent_scout.ui.theme import PALETTE
from talent_scout.ui.view_models import (
    ReportViewModel,
    employer_distribution,
    recency_distribution,
    title_distribution,
)

_SAMPLE_NOTE = (
    "All counts describe the retrieved and confirmed postings in this "
    "research sample. They are not total market vacancy counts."
)


def _bar(rows: list[dict], labels: str, values: str, title: str) -> go.Figure:
    # Reverse so the largest value renders at the top.
    ordered = list(reversed(rows))

    figure = go.Figure(
        go.Bar(
            x=[row[values] for row in ordered],
            y=[row[labels] for row in ordered],
            orientation="h",
            marker_color=PALETTE["primary"],
            text=[row[values] for row in ordered],
            textposition="outside",
        )
    )

    figure.update_layout(
        title=title,
        margin={"l": 10, "r": 30, "t": 40, "b": 10},
        height=max(220, 44 * len(ordered) + 80),
        xaxis_title="Number of postings",
        yaxis_title=None,
        plot_bgcolor=PALETTE["surface"],
        paper_bgcolor=PALETTE["surface"],
        font={"color": PALETTE["text"], "size": 12},
    )

    figure.update_xaxes(
        gridcolor=PALETTE["border"],
        zerolinecolor=PALETTE["border"],
        rangemode="tozero",
    )

    figure.update_yaxes(gridcolor=PALETTE["surface"])

    return figure


def render_demand(vm: ReportViewModel) -> None:
    employers = employer_distribution(vm)
    titles = title_distribution(vm)
    recency = recency_distribution(vm)

    if not employers and not titles and not recency["rows"]:
        st.info("No demand evidence is available in the verified catalog for this run.")

        return

    if employers:
        st.subheader("Leading employers")

        st.plotly_chart(
            _bar(employers, "employer", "postings", "Postings per employer"),
            width="stretch",
            key="ts_demand_employers",
        )

        denominators = {row["denominator"] for row in employers}

        st.caption(
            "Denominator: confirmed postings in the cohort "
            f"({', '.join(str(d) for d in sorted(denominators, key=str))}). "
            + _SAMPLE_NOTE
        )

    if titles:
        st.subheader("Posting title distribution")

        st.plotly_chart(
            _bar(titles, "title", "postings", "Postings per title"),
            width="stretch",
            key="ts_demand_titles",
        )

    if recency["rows"]:
        st.subheader("Posting recency")

        for row in recency["rows"]:
            st.write(
                f"- {row['label']}: {row['postings']} of {row['denominator']} postings"
            )

            if row["statement"]:
                st.caption(row["statement"])

        metrics = recency["metrics"]

        if metrics.get("recent") is not None and metrics.get("total"):
            st.progress(
                min(1.0, metrics["recent"] / max(1, metrics["total"])),
                text=(
                    f"{metrics['recent']} of {metrics['total']} postings "
                    "inside the recency window"
                ),
            )

    st.caption(_SAMPLE_NOTE)
