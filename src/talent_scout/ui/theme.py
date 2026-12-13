"""Design tokens and presentation helpers.

Centralizes the visual language of the research workspace:
neutral slate surfaces, a muted blue primary accent, restrained
amber for limited execution and green reserved for verified
success. Status is always conveyed through text, never color
alone.
"""

from __future__ import annotations

import streamlit as st

PALETTE = {
    "primary": "#2563EB",
    "primary_soft": "#DBEAFE",
    "surface": "#FFFFFF",
    "surface_muted": "#F8FAFC",
    "border": "#E2E8F0",
    "text": "#0F172A",
    "text_muted": "#64748B",
    "success": "#15803D",
    "success_soft": "#DCFCE7",
    "warning": "#B45309",
    "warning_soft": "#FEF3C7",
    "danger": "#B91C1C",
    "danger_soft": "#FEE2E2",
}

BASE_CSS = """
<style>
    div[data-testid="stVerticalBlock"] > div:has(> div[data-testid="stDataFrame"]) {
        border: 1px solid {border};
        border-radius: 6px;
    }
    .ts-kicker {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {text_muted};
    }
    .ts-meta {
        font-size: 0.85rem;
        color: {text_muted};
    }
    .ts-status-pill {
        display: inline-block;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        border: 1px solid {border};
        font-size: 0.78rem;
        font-weight: 600;
    }
    .ts-pill-success {
        background: {success_soft};
        color: {success};
        border-color: {success};
    }
    .ts-pill-warning {
        background: {warning_soft};
        color: {warning};
        border-color: {warning};
    }
    .ts-pill-danger {
        background: {danger_soft};
        color: {danger};
        border-color: {danger};
    }
    .ts-pill-neutral {
        background: {surface_muted};
        color: {text_muted};
    }
    .ts-note {
        font-size: 0.82rem;
        color: {text_muted};
    }
    .ts-lead {
        font-size: 1.02rem;
        color: {text};
        line-height: 1.55;
    }
    .ts-meta-line {
        font-size: 0.88rem;
        color: {text_muted};
        margin-bottom: 0.15rem;
    }
</style>
"""


def base_css() -> str:
    """Render the scoped base stylesheet with palette values."""

    css = BASE_CSS

    for key, value in PALETTE.items():
        css = css.replace("{" + key + "}", value)

    return css


def reading_column(ratio: tuple[int, int] = (3, 1)):
    """Return the first column of a constrained reading layout.

    On wide screens this yields a comfortable reading measure for
    long report text; on narrow screens Streamlit stacks columns
    and the text uses the full width. Uses only supported layout
    controls, no undocumented CSS selectors.
    """

    return st.columns(ratio)[0]


def status_pill(label: str, *, kind: str = "neutral") -> str:
    """Render a status pill. ``kind`` is one of success/warning/danger/neutral."""

    allowed = {"success", "warning", "danger", "neutral"}

    if kind not in allowed:
        raise ValueError(f"Unknown status pill kind: {kind}")

    return f'<span class="ts-status-pill ts-pill-{kind}">{label}</span>'


def verified_pill() -> str:
    return status_pill("BRIEF VERIFIED", kind="success")


def unverified_pill() -> str:
    return status_pill("BRIEF NOT VERIFIED", kind="danger")


def historical_pill() -> str:
    """Historical artifact without execution-status metadata.

    The uncertainty is preserved and the research is explicitly
    identified as historical; missing metadata is never invented.
    """

    return status_pill(
        "HISTORICAL RESEARCH \u2014 STATUS NOT RECORDED",
        kind="neutral",
    )


def execution_pill(execution_status: str | None) -> str:
    """Render execution status with a text label plus color."""

    labels = {
        "complete": ("EXECUTION COMPLETE", "success"),
        "limited": ("EXECUTION LIMITED", "warning"),
        "failed": ("EXECUTION FAILED", "danger"),
    }

    if execution_status in labels:
        label, kind = labels[execution_status]

        return status_pill(label, kind=kind)

    return status_pill("EXECUTION STATUS UNKNOWN", kind="neutral")
