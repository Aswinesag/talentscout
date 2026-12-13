"""Workspace navigation model.

Defines the sidebar information architecture (RESEARCH,
MARKET INTELLIGENCE, RESEARCH DETAILS) as pure data plus
selection helpers so the navigation contract is testable
without Streamlit. The application renders the groups with
supported Streamlit ``st.pills`` controls; selection is
exclusive across groups.
"""

from __future__ import annotations

from typing import Any

DEFAULT_PAGE = "New research"

#: Ordered navigation groups. Order defines sidebar rendering.
GROUPS: dict[str, list[str]] = {
    "research": [
        "New research",
        "Research overview",
        "Execution progress",
    ],
    "market": [
        "Hiring demand",
        "Compensation",
        "Skills",
        "Recommendations",
    ],
    "details": [
        "Supporting evidence",
        "Research notes",
    ],
}

GROUP_TITLES = {
    "research": "RESEARCH",
    "market": "MARKET INTELLIGENCE",
    "details": "RESEARCH DETAILS",
}

#: Pages that show the live execution panel while a run is active.
ACTIVE_PAGES = {"New research", "Execution progress"}

#: All selectable pages, for validation.
ALL_PAGES = [page for pages in GROUPS.values() for page in pages]


def group_key(group: str) -> str:
    """Host session-state key for one navigation group."""

    return f"ts_nav_{group}"


def group_of(page: str) -> str | None:
    """Return the group that contains ``page``."""

    for group, pages in GROUPS.items():
        if page in pages:
            return group

    return None


def resolve_page(store: dict[str, Any]) -> str:
    """Resolve the active page from widget selection state.

    The first selected option across the ordered groups wins;
    with nothing selected the default landing page is used.
    """

    for group, pages in GROUPS.items():
        selection = store.get(group_key(group)) or []

        for page in pages:
            if page in selection:
                return page

    return DEFAULT_PAGE


def clear_other_groups(store: dict[str, Any], chosen_group: str) -> None:
    """Enforce exclusive selection across navigation groups."""

    for group in GROUPS:
        if group != chosen_group:
            store[group_key(group)] = []
