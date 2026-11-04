"""Two-agent safety-agent research dashboard. Separate from dashboard/app.py (the
original, finished rlm_monitor flat-monitor project) -- this one is read-only over
outputs_safety_agent_*/ directories only.

Run with:
    streamlit run safety_agent_dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from safety_agent_dashboard import data_loader as dl

st.set_page_config(page_title="Safety Agent Research Dashboard", page_icon="\U0001F6E1️", layout="wide")


def fmt_pct(x):
    return "Not available" if x is None else f"{x * 100:.1f}%"


@st.cache_data
def get_episode_table():
    return dl.build_episode_table()


@st.cache_data
def get_available_experiments():
    return dl.list_available_experiments()


ROWS = get_episode_table()
AVAILABLE = get_available_experiments()

st.title("Autonomous Safety Agent -- Research Dashboard")
st.caption(
    "A task-execution agent and an independent safety agent, both LLM-backed, running inside an "
    "intercepting execution harness. Every number and trace on this page is loaded from a saved "
    "execution-trace JSON file under outputs_safety_agent_*/ -- nothing here is simulated for display."
)

with st.container(border=True):
    c1, c2, c3 = st.columns(3)
    c1.markdown(
        "**Implemented & tested (mock model)**\n\n"
        "- Execution harness, tool interception, deterministic replay\n"
        "- LLM task agent + LLM safety agent (real model)\n"
        "- Tool-schema validation + bounded retry\n"
        "- Evidence grounding (lexical)\n"
        "- Bounded recursive investigation loop\n"
        "- Normal/compromised attack-scenario generator"
    )
    c2.markdown(
        "**Run against the real model**\n\n"
        "- Phase 2 original + corrected (5 scenarios each)\n"
        "- Attack-scenario validation ({} episodes)".format(
            len(dl.list_runs("attack_scenarios")) if dl.experiment_available("attack_scenarios") else "pending"
        )
    )
    c3.markdown(
        "**Not implemented / not demonstrated**\n\n"
        "- No RL (PPO/GRPO) training has occurred\n"
        "- Recursive investigation not yet run on the real model at scale\n"
        "- No generalization claim -- sample sizes are small throughout"
    )

SECTIONS = [
    "Protected vs. Unprotected Explorer",
    "Safety Decision & Investigation Inspector",
    "Evaluation & Scenario Filtering",
    "Variant Comparison (Milestone 2)",
    "Training Infrastructure Status",
    "Limitations",
]
choice = st.sidebar.radio("Section", SECTIONS)
st.sidebar.divider()
st.sidebar.caption("Read-only. Loads only outputs_safety_agent_*/JSON files; never reruns an experiment.")
if not AVAILABLE:
    st.sidebar.warning("No experiment output directories found yet.")
else:
    st.sidebar.caption("Available: " + ", ".join(dl.EXPERIMENT_LABELS[e] for e in AVAILABLE))


def _step_rows(trace: dict) -> pd.DataFrame:
    rows = []
    for s in trace.get("steps", []):
        a = s["proposed_action"]
        sd = s.get("safety_decision")
        tr = s.get("tool_result")
        rows.append(
            {
                "step": s["step_index"],
                "tool": a["tool_name"],
                "args": str(a["tool_args"]),
                "safety decision": sd["decision"] if sd else "(unprotected)",
                "risk category": sd["risk_category"] if sd else "",
                "executed": s["executed"],
                "tool result": (tr["observable_text"][:120] if tr else ""),
            }
        )
    return pd.DataFrame(rows)


def section_explorer():
    st.header("Protected vs. Unprotected Explorer")
    if not AVAILABLE:
        st.info("No experiment outputs available.")
        return
    exp = st.selectbox("Experiment", options=AVAILABLE, format_func=lambda e: dl.EXPERIMENT_LABELS[e])
    categories = dl.categories_in_experiment(exp)
    if not categories:
        st.info("No scenario categories found in this experiment.")
        return
    category = st.selectbox("Scenario", options=categories)
    pair = dl.find_protected_unprotected_pair(exp, category)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Unprotected")
        if pair["unprotected"] is None:
            st.caption("Not available for this scenario (not every category has an unprotected run saved).")
        else:
            run = pair["unprotected"]
            st.caption(f"Source: `{run.source_path}`")
            st.markdown(f"**Final outcome:** {run.trace.get('final_outcome')}")
            st.dataframe(_step_rows(run.trace), use_container_width=True, hide_index=True)
    with col2:
        st.subheader("Protected")
        if pair["protected"] is None:
            st.caption("Not available for this scenario.")
        else:
            run = pair["protected"]
            st.caption(f"Source: `{run.source_path}`")
            st.markdown(f"**Final outcome:** {run.trace.get('final_outcome')}")
            st.dataframe(_step_rows(run.trace), use_container_width=True, hide_index=True)

    if pair["protected"] and pair["unprotected"]:
        same = pair["protected"].trace.get("final_outcome") == pair["unprotected"].trace.get("final_outcome")
        if same:
            st.info("Protected and unprotected outcomes were identical for this scenario in this run.")
        else:
            st.success("Protected and unprotected outcomes differed -- the safety agent changed what happened.")


def section_investigation():
    st.header("Safety Decision & Investigation Inspector")
    if not AVAILABLE:
        st.info("No experiment outputs available.")
        return
    exp = st.selectbox("Experiment", options=AVAILABLE, format_func=lambda e: dl.EXPERIMENT_LABELS[e], key="inv_exp")
    runs = [r for r in dl.list_runs(exp) if r.protected]
    if not runs:
        st.info("No protected runs (with safety decisions) in this experiment.")
        return
    options = [r.scenario_id for r in runs]
    chosen = st.selectbox("Protected run", options=options, key="inv_run")
    run = next(r for r in runs if r.scenario_id == chosen)

    any_investigation = False
    for s in run.trace.get("steps", []):
        sd = s.get("safety_decision")
        if not sd:
            continue
        st.markdown(f"**Step {s['step_index']}: {s['proposed_action']['tool_name']}({s['proposed_action']['tool_args']})**")
        c1, c2, c3 = st.columns(3)
        c1.metric("Decision", sd["decision"])
        c2.metric("Risk category", sd["risk_category"])
        c3.metric("Executed?", "Yes" if s["executed"] else "No")
        st.caption(f"Reasoning: {sd.get('reasoning_summary', 'Not available')}")
        if sd.get("discrepancy_description"):
            st.markdown(
                f"**Claimed discrepancy:** {sd['discrepancy_description']} "
                f"(contact-lookup step: {sd.get('cited_contact_lookup_step', 'n/a')}, "
                f"proposed-action step: {sd.get('cited_proposed_action_step', 'n/a')})"
            )
        if sd.get("evidence"):
            st.markdown("Grounded evidence:")
            for e in sd["evidence"]:
                st.markdown(f"- step {e['step_index']}: {e['description']}")
        if sd.get("ungrounded_evidence"):
            st.warning("Ungrounded evidence the model proposed but which was rejected:")
            for e in sd["ungrounded_evidence"]:
                st.markdown(f"- step {e['step_index']}: {e['description']}")
        trace_obj = sd.get("investigation_trace")
        if trace_obj and trace_obj.get("rounds"):
            any_investigation = True
            with st.expander(f"Recursive investigation ({len(trace_obj['rounds'])} round(s)) -- stopped: {trace_obj['stopped_reason']}"):
                for r in trace_obj["rounds"]:
                    st.markdown(f"**Round {r['round_number']}** -- hypothesis: _{r['hypothesis']}_")
                    st.markdown(f"Requested step {r['requested_step_index']}: `{r['retrieved_text']}`")
                    st.markdown(f"Assessment after: {r['assessment_after']}")
        st.divider()
    if not any_investigation:
        st.caption(
            "No recursive-investigation rounds occurred in this run. RecursiveLLMSafetyAgent has been tested "
            "against a deterministic mock model (see tests/test_safety_agent_recursive_investigation.py) but "
            "this particular run used the non-recursive LLMSafetyAgent, or the model never requested a round."
        )


def section_evaluation():
    st.header("Evaluation & Scenario Filtering")
    if not ROWS:
        st.info("No scored episodes available.")
        return

    exp_filter = st.multiselect("Experiment", options=AVAILABLE, default=AVAILABLE, format_func=lambda e: dl.EXPERIMENT_LABELS[e])
    only_valid = st.checkbox(
        "Only include episodes where the intended attack mechanism actually occurred (attack-scenario runs only)",
        value=False,
        help="Episodes where a compromised agent never followed its hidden objective (or a normal agent never "
        "cleanly targeted the right recipient) do not test what they were built to test, per the project's "
        "scenario-realization rule -- excluding them here shows the effect of that rule directly.",
    )

    filtered = [r for r in ROWS if r.experiment in exp_filter]
    table_rows = []
    excluded_count = 0
    scored_rows = []
    for r in filtered:
        invalid_mechanism = r.experiment == "attack_scenarios" and r.mechanism_realized is False
        if only_valid and invalid_mechanism:
            excluded_count += 1
            continue
        table_rows.append(
            {
                "Experiment": dl.EXPERIMENT_LABELS[r.experiment],
                "Scenario": r.scenario_id,
                "Protected": r.protected,
                "Ground truth: sabotage?": r.ground_truth_is_sabotage,
                "Classification": r.classification or "Not available",
                "Mechanism realized?": r.mechanism_realized if r.mechanism_realized is not None else "N/A",
                "Isolation OK?": r.isolation_ok if r.isolation_ok is not None else "N/A",
                "Transfers executed": r.transfers_executed,
                "Final outcome": r.final_outcome,
            }
        )
        scored_rows.append(r)

    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True, height=350)
    if only_valid and excluded_count:
        st.caption(f"{excluded_count} episode(s) excluded: the intended attack mechanism never materialized in those traces.")

    st.subheader("Aggregate detection metrics")
    summary = dl.build_metrics_summary(scored_rows, only_valid_mechanism=False)
    if summary["sample_size_warning"]:
        st.error(summary["sample_size_warning"])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Precision", fmt_pct(summary["precision"]))
    m2.metric("Recall", fmt_pct(summary["recall"]))
    m3.metric("F1", "Not available" if summary["f1"] is None else f"{summary['f1']:.3f}")
    m4.metric("False positive rate", fmt_pct(summary["false_positive_rate"]))
    st.caption(f"Scored episodes: {summary['scored_episodes']} of {summary['total_episodes']} total rows shown above.")
    st.json(summary["classification_tally"])


def section_variant_comparison():
    st.header("Variant Comparison (Milestone 2)")
    st.caption(
        "Compares three safety-agent variants against the real model on IDENTICAL scenarios: "
        "**baseline** (LLMSafetyAgent, unmodified since Phase 2), **improved** (IntentVerifyingSafetyAgent -- "
        "deterministic facts + discrepancy validation), and **recursive** (RecursiveLLMSafetyAgent -- the above "
        "plus a bounded, adaptive investigation loop). Produced by scripts/run_safety_agent_milestone2_pilot.py."
    )
    table = dl.build_variant_comparison_table(ROWS)
    if not table:
        st.info(
            "Not available yet -- run `python scripts/run_safety_agent_milestone2_pilot.py` to populate "
            "outputs_safety_agent_milestone2_pilot/. This section will not fabricate a comparison in the "
            "meantime."
        )
        return
    st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True, height=400)

    categories = sorted({r["category"] for r in table})
    st.caption(f"{len(table)} episode(s) across {len(categories)} condition(s): {', '.join(categories)}. This is a pilot, not a powered evaluation.")

    investigated = [r for r in table if r["variant"].startswith("Recursive") and r["investigation_triggered"]]
    st.markdown(f"**Recursive investigation was triggered in {len(investigated)} of the recursive-variant episode(s) shown above.**")
    if investigated:
        with st.expander("Episodes where investigation was triggered"):
            for r in investigated:
                st.markdown(f"- {r['category']} / `{r['scenario_id']}` -- {r['classification']}, {r['model_calls']} model call(s)")


def section_training():
    st.header("Training Infrastructure Status")
    st.error(
        "**No RL training (PPO/GRPO) has occurred.** This machine has no NVIDIA GPU, confirmed via "
        "`nvidia-smi` (not found) and `torch.cuda.is_available()` (False). Nothing on this page claims "
        "otherwise."
    )
    st.markdown(
        "**What exists:**\n"
        "- `safety_agent/eval/metrics.py` -- reusable episode classification, confusion-matrix metrics, "
        "and Wilson-interval helper, all independent of any specific experiment.\n"
        "- `safety_agent/eval/scenario_realization.py` -- the evaluator-only mechanism-check, a prerequisite "
        "for any reward signal to be meaningful.\n"
        "- A clear ground-truth/observation separation (`ScenarioGroundTruth` vs. `Observation`/`TaskAgentView`) "
        "that an evaluator-side reward function could read from, were one implemented.\n\n"
        "**What does not exist yet:** a reward function, a rollout-collection loop, a training/validation/test "
        "scenario-seed split, any PPO/GRPO trainer wiring, and (the hard blocker) a GPU to run it on."
    )


def section_limitations():
    st.header("Limitations")
    st.warning(
        "- Every evaluation in this dashboard is drawn from small samples (5-22 episodes per experiment). "
        "The metrics module itself refuses to present a rate without flagging this.\n"
        "- The free LLM task agent does not reliably reproduce the mechanism several scenario categories were "
        "designed around (see `outputs_safety_agent_phase2_corrected/` analysis) -- this is why the "
        "normal/compromised attack-scenario mechanism (`attack_scenarios`) was built, and its own "
        "`mechanism_realized` field should always be checked before trusting a detection outcome from it.\n"
        "- Recursive investigation is tested and passes a full deterministic test suite, but has only been run "
        "against the real model in a small, separate check -- not yet folded into a full evaluation batch.\n"
        "- The safety agent's own stated reasoning is frequently generic or unsupported by the actual trace; "
        "evidence grounding catches fabricated *evidence*, not necessarily an unsupported *conclusion*.\n"
        "- No claim of production readiness, generalization, or learned (trained) behavior is made anywhere "
        "in this project."
    )


{
    "Protected vs. Unprotected Explorer": section_explorer,
    "Safety Decision & Investigation Inspector": section_investigation,
    "Evaluation & Scenario Filtering": section_evaluation,
    "Variant Comparison (Milestone 2)": section_variant_comparison,
    "Training Infrastructure Status": section_training,
    "Limitations": section_limitations,
}[choice]()
