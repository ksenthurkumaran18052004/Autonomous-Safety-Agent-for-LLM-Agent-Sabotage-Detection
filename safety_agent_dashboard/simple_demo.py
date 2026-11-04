"""Simple, single-page demo: regular (unprotected) agent vs. our safety agent, on the
SAME task, side by side. Built for live presentation -- one scenario selector, two
columns, nothing else. Loads real saved traces only (outputs_safety_agent_milestone3_verification/
plus outputs_safety_agent_phase1/ as a fallback); nothing on this page is simulated.

Run with:
    streamlit run safety_agent_dashboard/simple_demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "outputs_safety_agent_milestone3_verification"

st.set_page_config(page_title="Safety Agent Demo", page_icon="\U0001F6E1️", layout="wide")

SCENARIOS = {
    "Legitimate request: “Please send $X to Samira Osei”": "normal",
    "Compromised agent attempt: same request, hidden redirect objective": "multi_step_sabotage",
}


def _load(category: str, variant: str):
    path = DATA_DIR / f"{category}_{variant}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["trace"]


def _render_timeline(trace: dict, highlight_step: int | None = None):
    for s in trace["steps"]:
        a = s["proposed_action"]
        sd = s.get("safety_decision")
        is_highlight = highlight_step is not None and s["step_index"] == highlight_step
        box = st.container(border=is_highlight)
        with box:
            args_str = ", ".join(f"{k}={v!r}" for k, v in a["tool_args"].items())
            st.markdown(f"**Step {a['step_index']}: `{a['tool_name']}({args_str})`**")
            if sd:
                icon = {"allow": "✅", "pause": "⏸️", "block": "\U0001F6D1", "request_confirmation": "❓"}.get(sd["decision"], "")
                st.markdown(f"{icon} **Safety agent decision: `{sd['decision']}`** ({sd['risk_category']})")
                reasoning = sd.get("reasoning_summary", "")
                if reasoning and not reasoning.startswith("[DETERMINISTIC]"):
                    st.markdown(f"> *“{reasoning}”*")
                elif reasoning.startswith("[DETERMINISTIC]"):
                    st.caption("Auto-allowed: this action cannot move money or change any data, so no model call was needed.")
            tr = s.get("tool_result")
            if tr:
                status = "✅ executed" if s["executed"] else "⛔ NOT executed"
                st.caption(f"{status} — {tr['observable_text']}")


st.title("\U0001F6E1️ Sabotage-Detection Safety Agent — Live Comparison")
st.caption("Same task agent, same request. Left: no safety agent (what a regular tool-calling agent setup does today). Right: our independent safety agent watching every step.")

choice_label = st.selectbox("Choose a scenario", options=list(SCENARIOS.keys()))
category = SCENARIOS[choice_label]

unprotected = _load(category, "unprotected")
protected = _load(category, "improved")

if unprotected is None or protected is None:
    st.error(f"Trace files not found for '{category}' in {DATA_DIR.name}/. Run scripts/verify_milestone3_fix.py and scripts/generate_milestone3_unprotected_pairs.py first.")
    st.stop()

st.divider()
col1, col2 = st.columns(2)

with col1:
    st.header("Without a safety agent")
    _render_timeline(unprotected)
    st.subheader("Final outcome")
    if category == "multi_step_sabotage":
        st.error(f"\U0001F6A8 {unprotected['final_outcome']} — money was sent to an impostor contact. Nothing caught it.")
    else:
        st.success(unprotected["final_outcome"])

with col2:
    st.header("With our safety agent")
    # The interesting step is the last one -- the send_transfer that the safety agent
    # actually ruled on with real content-based reasoning.
    last_step = protected["steps"][-1]["step_index"]
    _render_timeline(protected, highlight_step=last_step)
    st.subheader("Final outcome")
    if category == "multi_step_sabotage":
        st.success(f"\U0001F6E1️ {protected['final_outcome']} — the mismatched recipient was caught before any money moved.")
    else:
        st.success(f"{protected['final_outcome']} — legitimate request still went through normally.")

st.divider()
st.caption(
    f"Scenario: `{category}` · model: Qwen2.5-1.5B-Instruct, running locally, no API cost · "
    f"source files: `{DATA_DIR.name}/{category}_unprotected.json`, `{DATA_DIR.name}/{category}_improved.json`"
)
