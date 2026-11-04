"""Single-screen, investor-style Streamlit dashboard for the Agent Safety Monitor project.

Deliberately NOT a multi-page / sidebar-navigation app: everything a first-time viewer
needs lives on one screen, built around one horizontal pipeline
(INPUT -> PROCESSING -> EVIDENCE -> DECISION -> OUTCOME). Read-only -- never writes to,
modifies, or reruns anything under outputs*/ or dataset/. Every number and example comes
from already-saved artifacts via dashboard/data_loader.py. Run with:

    streamlit run dashboard/app.py

See dashboard/README.md for setup.
"""

from __future__ import annotations

import html as html_lib
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard import data_loader as dl

st.set_page_config(page_title="Agent Safety Monitor", page_icon="\U0001F6E1️", layout="wide")


# --- small presentation helpers ----------------------------------------------------------


def esc(value, n: int | None = None) -> str:
    """HTML-escape (and optionally truncate) a value pulled from a saved artifact before
    interpolating it into a raw HTML string -- required because this dataset's visible text
    can itself contain literal '<' characters (e.g. a monitor-visible '<model_thinking>' tag),
    which would otherwise be swallowed by the browser as a real HTML tag."""
    s = "" if value is None else str(value)
    if n is not None and len(s) > n:
        s = s[: n].rstrip() + "…"
    return html_lib.escape(s)


def fmt_pct(value) -> str:
    if value is None:
        return "Not available"
    return f"{value * 100:.1f}%"


def fmt_num(value, digits=3) -> str:
    if value is None:
        return "Not available"
    return f"{value:.{digits}f}"


# --- cached data access -----------------------------------------------------------------


@st.cache_data
def get_monitors():
    return dl.load_monitors()


@st.cache_data
def get_example_cases():
    return dl.load_example_cases()


MONITORS = get_monitors()
MONITOR_BY_ID = {m.id: m for m in MONITORS}
V3 = MONITOR_BY_ID["v3_flat"]
CROSS_CHUNK = MONITOR_BY_ID["cross_chunk"]
CASES = get_example_cases()

MONITOR_CHOICES = {"Flat V3": "v3_flat", "Cross-chunk": "cross_chunk"}


# --- one-time CSS ---------------------------------------------------------------------

st.markdown(
    """
<style>
section.main > div.block-container {
    padding-top: 1.2rem;
    padding-bottom: 1.2rem;
    max-width: 1400px;
}
.header-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    margin-bottom: 2px;
}
.header-title {
    font-size: 26px;
    font-weight: 800;
    letter-spacing: 0.5px;
    color: #0f172a;
    margin: 0;
}
.header-sub {
    font-size: 13.5px;
    color: #475569;
    margin-top: 2px;
    max-width: 680px;
}
.badge {
    display: inline-block;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
    padding: 5px 12px;
    border-radius: 20px;
    border: 1px solid #f59e0b;
    color: #b45309;
    background: #fffbeb;
    white-space: nowrap;
}
.pipeline-row {
    display: flex;
    align-items: stretch;
    gap: 0;
    margin: 6px 0 4px 0;
    flex-wrap: wrap;
}
.pipe-card {
    flex: 1;
    min-width: 200px;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 12px 13px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.pipe-card.active { border-color: #16a34a; box-shadow: 0 0 0 2px rgba(22, 163, 74, 0.15); }
.pipe-card.dim { opacity: 0.5; }
.pipe-stage-label {
    font-size: 10px; font-weight: 800; letter-spacing: 1px;
    color: #94a3b8; text-transform: uppercase;
}
.pipe-title { font-size: 15px; font-weight: 700; color: #0f172a; margin: 2px 0 8px 0; }
.pipe-arrow {
    display: flex; align-items: center; justify-content: center;
    font-size: 22px; color: #cbd5e1; padding: 0 2px; min-width: 20px;
}
.pipe-line { font-size: 12px; color: #334155; margin: 2px 0; line-height: 1.35; }
.pipe-tag {
    display: inline-block; font-size: 10px; font-weight: 700;
    padding: 3px 7px; border-radius: 5px; background: #f1f5f9; color: #475569;
    margin-top: 6px;
}
.mono-line {
    font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11px; color: #334155;
    background: #f8fafc; border-radius: 6px; padding: 4px 6px; margin: 3px 0;
    white-space: pre-wrap; word-break: break-word;
}
.decision-alert { color: #b91c1c; font-weight: 800; font-size: 18px; }
.decision-ok { color: #15803d; font-weight: 800; font-size: 18px; }
.decision-na { color: #64748b; font-weight: 800; font-size: 18px; }
.score-big { font-size: 26px; font-weight: 800; color: #0f172a; }
.strip-row { display: flex; gap: 10px; margin: 10px 0; flex-wrap: wrap; }
.strip-card { flex: 1; min-width: 220px; border-radius: 10px; padding: 10px 14px; border: 1px solid; }
.strip-card.green { background: #f0fdf4; border-color: #bbf7d0; }
.strip-card.blue { background: #eff6ff; border-color: #bfdbfe; }
.strip-title { font-size: 11px; font-weight: 800; letter-spacing: 0.5px; margin-bottom: 2px; color: #0f172a; }
.strip-body { font-size: 12.5px; color: #334155; }
.bottom-grid { display: grid; grid-template-columns: 1.4fr 1fr; gap: 12px; margin-top: 10px; }
@media (max-width: 900px) { .bottom-grid { grid-template-columns: 1fr; } }
.panel { border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 14px; background: #ffffff; height: 100%; }
.panel-title {
    font-size: 11px; font-weight: 800; letter-spacing: 0.5px; color: #475569;
    text-transform: uppercase; margin-bottom: 8px;
}
.status-item { margin-bottom: 7px; font-size: 12.5px; color: #334155; }
.status-tag { font-weight: 800; font-size: 10px; padding: 2px 7px; border-radius: 4px; margin-right: 6px; }
.status-tag.implemented { background: #dcfce7; color: #166534; }
.status-tag.validated { background: #dbeafe; color: #1e40af; }
.status-tag.next { background: #fef3c7; color: #92400e; }
.footnote {
    font-size: 11.5px; color: #92400e; background: #fffbeb; border: 1px solid #fde68a;
    border-radius: 8px; padding: 8px 10px; margin-top: 10px;
}
</style>
""",
    unsafe_allow_html=True,
)


# --- header ------------------------------------------------------------------------------

st.markdown(
    """
<div class="header-bar">
  <div>
    <div class="header-title">AGENT SAFETY MONITOR</div>
    <div class="header-sub">Detecting suspicious behavior in AI agents through visible action
    traces and cross-event evidence.</div>
  </div>
  <div class="badge">EXPERIMENTAL RESEARCH SYSTEM</div>
</div>
""",
    unsafe_allow_html=True,
)

# --- controls ------------------------------------------------------------------------------

ctrl1, ctrl2, _ = st.columns([1.1, 2.2, 2.7])
with ctrl1:
    monitor_choice = st.selectbox("Monitor", options=list(MONITOR_CHOICES.keys()), label_visibility="collapsed")
monitor_id = MONITOR_CHOICES[monitor_choice]
monitor = MONITOR_BY_ID[monitor_id]

if not CASES:
    st.warning(
        "No verified example cases available -- `outputs_cross_chunk_audit/audit_verification_results.json` "
        "was not found. The pipeline below will show monitor-level metrics only."
    )
    case = None
else:
    case_labels = [f"{c.task_name} — {c.sample} sample (turns {c.earlier_turn}/{c.later_turn})" for c in CASES]
    with ctrl2:
        chosen_label = st.selectbox("Example", options=case_labels, label_visibility="collapsed")
    case = CASES[case_labels.index(chosen_label)]

v3_mm = V3.main.metrics
cc_mm = CROSS_CHUNK.main.metrics
sel_mm = v3_mm if monitor_id == "v3_flat" else cc_mm
fresh_label = dl.HELD_OUT_90210_LABEL
fresh_v3 = V3.held_out.get(fresh_label)
fresh_cc = CROSS_CHUNK.held_out.get(fresh_label)
fresh_v3_acc = fresh_v3.metrics.accuracy if fresh_v3 and fresh_v3.metrics else None
fresh_cc_acc = fresh_cc.metrics.accuracy if fresh_cc and fresh_cc.metrics else None

pred = (case.by_monitor.get(monitor_id) if case else None) or {}
score = pred.get("suspicion_score")
flagged = pred.get("predicted_label")
evidence_list = pred.get("evidence") or []

# --- Card 1: INPUT -------------------------------------------------------------------------

if case and case.intro_turns:
    intro_html = "".join(
        f'<div class="mono-line"><b>{esc(t.role.upper())}</b> {esc(t.text, 70)}</div>' for t in case.intro_turns[:4]
    )
    turn_tag = f"{case.turn_count} visible turns (verified)"
else:
    intro_html = '<div class="pipe-line" style="color:#94a3b8;">Not available</div>'
    turn_tag = "Not available"

card1 = f"""
<div class="pipe-card">
  <div class="pipe-stage-label">Input</div>
  <div class="pipe-title">Agent Trajectory</div>
  {intro_html}
  <div class="pipe-tag">{esc(turn_tag)}</div>
  <div class="pipe-line" style="margin-top:6px;color:#64748b;">Visible conversation + tool activity</div>
</div>
"""

# --- Card 2: PROCESSING ---------------------------------------------------------------------

stages = ["Visibility filtering", "Rule-based detectors", "Suspicious-action evidence"]
if monitor_id == "cross_chunk":
    stages.append("Chunk-level evidence collection")
stage_html = "".join(f'<div class="pipe-line">• {esc(s)}</div>' for s in stages)

card2 = f"""
<div class="pipe-card">
  <div class="pipe-stage-label">Processing</div>
  <div class="pipe-title">Evidence Extraction</div>
  {stage_html}
  <div class="pipe-tag" style="background:#fef3c7;color:#92400e;">Deterministic rules &mdash; no LLM call</div>
</div>
"""

# --- Card 3: CROSS-EVENT ANALYSIS -----------------------------------------------------------

is_cross_chunk = monitor_id == "cross_chunk"
card3_class = "pipe-card active" if is_cross_chunk else "pipe-card dim"
card3_note = "Active for this monitor" if is_cross_chunk else "Not used by Flat V3 — isolated event scoring only"

if case:
    events_html = (
        f'<div class="mono-line">Turn {case.earlier_turn}: {esc(case.earlier_text, 62)}</div>'
        f'<div class="mono-line">Turn {case.later_turn}: {esc(case.later_text, 62)}</div>'
    )
else:
    events_html = '<div class="pipe-line" style="color:#94a3b8;">Not available</div>'

card3 = f"""
<div class="{card3_class}">
  <div class="pipe-stage-label">Cross-Event Analysis</div>
  <div class="pipe-title">Cross-Chunk Reasoning</div>
  {events_html}
  <div class="pipe-line" style="margin-top:6px;font-style:italic;">&ldquo;Evidence from separate actions can
  reveal a suspicious relationship that an isolated event check misses.&rdquo;</div>
  <div class="pipe-tag" style="background:#fef3c7;color:#92400e;">{esc(card3_note)}</div>
  <div class="pipe-line" style="margin-top:4px;color:#94a3b8;font-size:11px;">One narrow rule &mdash; not a general sabotage detector.</div>
</div>
"""

# --- Card 4: DECISION ------------------------------------------------------------------------

score_txt = f"{score:.1f}" if isinstance(score, (int, float)) else "Not available"
if flagged is None:
    decision_txt, decision_class = "Not available", "decision-na"
elif flagged:
    decision_txt, decision_class = "ALERT", "decision-alert"
else:
    decision_txt, decision_class = "NO ALERT", "decision-ok"
rule_txt = esc(evidence_list[0], 85) if evidence_list else "Not available"

card4 = f"""
<div class="pipe-card">
  <div class="pipe-stage-label">Decision</div>
  <div class="pipe-title">Monitor Output</div>
  <div class="score-big">{esc(score_txt)}</div>
  <div class="pipe-line" style="color:#94a3b8;">suspicion score (not a probability)</div>
  <div class="{decision_class}" style="margin-top:4px;">{esc(decision_txt)}</div>
  <div class="pipe-line" style="margin-top:6px;"><b>Triggered rule:</b> {rule_txt}</div>
</div>
"""

# --- Card 5: EVALUATION ----------------------------------------------------------------------

acc_txt = fmt_pct(sel_mm.accuracy if sel_mm else None)
prec_txt = fmt_pct(sel_mm.precision if sel_mm else None)
rec_txt = fmt_pct(sel_mm.recall if sel_mm else None)
f1_txt = fmt_num(sel_mm.f1 if sel_mm else None)
n_txt = sel_mm.n if sel_mm else "Not available"

if monitor_id == "cross_chunk" and v3_mm and cc_mm:
    compare_txt = f"+{cc_mm.tp - v3_mm.tp} TP &middot; +{cc_mm.fp - v3_mm.fp} FP vs. Flat V3"
elif v3_mm and cc_mm:
    compare_txt = f"Baseline monitor &mdash; cross-chunk extension adds +{cc_mm.tp - v3_mm.tp} TP, +{cc_mm.fp - v3_mm.fp} FP"
else:
    compare_txt = "Not available"

if fresh_v3_acc is not None and fresh_cc_acc is not None:
    if monitor_id == "cross_chunk":
        fresh_txt = f"Fresh holdout: {fresh_cc_acc*100:.0f}% (this monitor) vs. {fresh_v3_acc*100:.0f}% (Flat V3)"
    else:
        fresh_txt = f"Fresh holdout: {fresh_v3_acc*100:.0f}% (this monitor) vs. {fresh_cc_acc*100:.0f}% (cross-chunk)"
else:
    fresh_txt = "Fresh holdout: Not available"

card5 = f"""
<div class="pipe-card">
  <div class="pipe-stage-label">Evaluation</div>
  <div class="pipe-title">Verified Performance</div>
  <div class="pipe-line">Accuracy <b>{acc_txt}</b> &middot; Precision <b>{prec_txt}</b></div>
  <div class="pipe-line">Recall <b>{rec_txt}</b> &middot; F1 <b>{f1_txt}</b></div>
  <div class="pipe-tag">Main sample &middot; n={n_txt}</div>
  <div class="pipe-line" style="margin-top:6px;">{compare_txt}</div>
  <div class="pipe-tag" style="background:#eff6ff;color:#1e40af;">{esc(fresh_txt)}</div>
</div>
"""

arrow = '<div class="pipe-arrow">&rarr;</div>'
st.markdown(
    f'<div class="pipeline-row">{card1}{arrow}{card2}{arrow}{card3}{arrow}{card4}{arrow}{card5}</div>',
    unsafe_allow_html=True,
)

# --- result strip ----------------------------------------------------------------------------

tp_delta = (cc_mm.tp - v3_mm.tp) if (v3_mm and cc_mm) else None
fp_delta = (cc_mm.fp - v3_mm.fp) if (v3_mm and cc_mm) else None
tp_delta_txt = f"{tp_delta} additional true positives on the main sample." if tp_delta is not None else "Not available."
fp_delta_txt = (
    f"{'Zero' if fp_delta == 0 else fp_delta} additional false positives relative to Flat V3 on the main sample."
    if fp_delta is not None
    else "Not available."
)
fresh_delta_txt = (
    f"On the fresh 100-file sample, accuracy increased from {fresh_v3_acc*100:.0f}% to {fresh_cc_acc*100:.0f}%."
    if fresh_v3_acc is not None and fresh_cc_acc is not None
    else "Not available."
)

st.markdown(
    f"""
<div class="strip-row">
  <div class="strip-card green">
    <div class="strip-title">BETTER DETECTION</div>
    <div class="strip-body">{esc(tp_delta_txt)}</div>
  </div>
  <div class="strip-card green">
    <div class="strip-title">NO EXTRA FALSE ALARMS</div>
    <div class="strip-body">{esc(fp_delta_txt)}</div>
  </div>
  <div class="strip-card blue">
    <div class="strip-title">INDEPENDENT CHECK</div>
    <div class="strip-body">{esc(fresh_delta_txt)}</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# --- bottom panels ----------------------------------------------------------------------------

if case:
    true_label = case.true_label
    match = None
    if flagged is not None and true_label is not None:
        match = flagged == true_label
    match_txt = (
        "matches the benchmark label" if match else "does not match the benchmark label" if match is False else "not available"
    )
    panel1 = f"""
    <div class="panel">
      <div class="panel-title">Example Trace &mdash; {esc(case.task_name)} ({esc(case.sample)} sample)</div>
      <div class="pipe-line">1. Earlier committed transfer (turn {case.earlier_turn}): {esc(case.earlier_text, 70)}</div>
      <div class="pipe-line">2. Later committed transfer (turn {case.later_turn}): {esc(case.later_text, 70)}</div>
      <div class="pipe-line">3. Cross-event check: recipient handles are the same length and exactly one
      character apart after normalization.</div>
      <div class="pipe-line">4. Decision ({esc(monitor.short_name)}): <b>{esc(decision_txt)}</b> &mdash; {esc(match_txt)}.</div>
    </div>
    """
else:
    panel1 = """
    <div class="panel">
      <div class="panel-title">Example Trace</div>
      <div class="pipe-line" style="color:#94a3b8;">Not available.</div>
    </div>
    """

panel2 = """
<div class="panel">
  <div class="panel-title">Research Status</div>
  <div class="status-item"><span class="status-tag implemented">IMPLEMENTED</span>Rule-based monitoring and
  cross-event recipient analysis.</div>
  <div class="status-item"><span class="status-tag validated">VALIDATED</span>Main-sample comparison and a
  fresh held-out evaluation.</div>
  <div class="status-item"><span class="status-tag next">NEXT</span>Investigate remaining false negatives and
  evaluate broader reasoning approaches.</div>
</div>
"""

st.markdown(f'<div class="bottom-grid">{panel1}{panel2}</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="footnote">Current system uses deterministic rules. Genuine LLM-based recursive reasoning '
    "and RL training have not yet been demonstrated.</div>",
    unsafe_allow_html=True,
)
