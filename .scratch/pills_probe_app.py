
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
