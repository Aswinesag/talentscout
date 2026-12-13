"""Scratch experiment: pills state behavior under AppTest."""

from streamlit.testing.v1 import AppTest

import streamlit as st

PAGE = "D:/TalentScout/.scratch/pills_probe_app.py"


def build():
    code = '''
import streamlit as st

st.pills(
    "nav",
    ["A", "B", "C"],
    selection_mode="single",
    key="ts_nav",
    label_visibility="collapsed",
)

chosen = st.session_state.get("ts_nav") or []

st.write(f"SELECTION={list(chosen)}")

if "B" in chosen:
    st.write("BRANCH_B")
'''
    with open(PAGE, "w", encoding="utf-8") as handle:
        handle.write(code)


def main():
    build()

    at = AppTest.from_file(PAGE, default_timeout=30)

    at.session_state["ts_nav"] = ["B"]

    at.run()

    first = [block.value for block in at.markdown if isinstance(block.value, str)]

    # Try tuple seeding.
    at2 = AppTest.from_file(PAGE, default_timeout=30)

    at2.session_state["ts_nav"] = ("B",)

    at2.run()

    second = [block.value for block in at2.markdown if isinstance(block.value, str)]

    # Try seeding after first run then rerun.
    at3 = AppTest.from_file(PAGE, default_timeout=30)

    at3.run()

    at3.session_state["ts_nav"] = ["B"]

    at3.run()

    third = [block.value for block in at3.markdown if isinstance(block.value, str)]

    return {"pre_list": first, "pre_tuple": second, "post_seed": third}
