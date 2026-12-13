"""Report downloads from validated data.

Downloads serialize the in-memory validated result or read the
exported artifact directory. They never trigger graph execution.
Markdown is rendered through the backend's validated renderer.
"""

from __future__ import annotations

import json

import streamlit as st

from talent_scout.reporting.markdown import render_markdown
from talent_scout.schemas.brief import HiringBrief
from talent_scout.ui.theme import base_css


def _file_bytes(name: str, payload: dict) -> bytes:
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def render_downloads(session) -> None:
    base_css()

    st.subheader("Download verified report artifacts")

    result = session.result

    if not result:
        st.info("No completed research report is available to download yet.")

        return

    brief = result.get("hiring_brief")
    catalog = result.get("evidence_catalog")
    verification = result.get("brief_verification")

    if brief is None:
        st.info("The verified hiring brief payload is unavailable.")

        return

    try:
        markdown_text = render_markdown(HiringBrief.model_validate(brief))

    except Exception:
        markdown_text = None

    columns = st.columns(3)

    columns[0].download_button(
        "hiring_brief.json",
        data=_file_bytes("hiring_brief.json", brief),
        file_name="hiring_brief.json",
        mime="application/json",
        key="ts_download_brief_json",
    )

    if markdown_text is not None:
        columns[1].download_button(
            "hiring_brief.md",
            data=markdown_text.encode("utf-8"),
            file_name="hiring_brief.md",
            mime="text/markdown",
            key="ts_download_brief_md",
        )

    if catalog is not None:
        columns[2].download_button(
            "evidence_catalog.json",
            data=_file_bytes("evidence_catalog.json", catalog),
            file_name="evidence_catalog.json",
            mime="application/json",
            key="ts_download_catalog",
        )

    if verification is not None:
        st.download_button(
            "verification_report.json",
            data=_file_bytes("verification_report.json", verification),
            file_name="verification_report.json",
            mime="application/json",
            key="ts_download_verification",
        )

    st.caption(
        "Downloads serialize the validated report already produced by "
        "this run; they never re-execute the research graph or call "
        "providers."
    )
