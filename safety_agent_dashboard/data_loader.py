"""Read-only data layer for the two-agent safety-agent dashboard. Deliberately separate
from `dashboard/` (which serves the original, finished rlm_monitor flat-monitor research
project) -- this package never imports from or writes to that one, or to any
outputs*/ or outputs_safety_agent_*/ directory. No Streamlit import here, so it is
testable standalone (see tests/test_safety_agent_dashboard_data_loader.py).

Every function degrades gracefully (returns None/[] rather than raising) when an
experiment directory or file is missing -- later experiments (e.g. the attack-scenario
validation) may legitimately not have been run yet on a fresh checkout.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from safety_agent.eval.metrics import EpisodeOutcome, classify_episode, summarize  # noqa: E402

EXPERIMENTS: Dict[str, str] = {
    "phase1_placeholder": "outputs_safety_agent_phase1",
    "phase2_original": "outputs_safety_agent_phase2",
    "phase2_corrected": "outputs_safety_agent_phase2_corrected",
    "attack_scenarios": "outputs_safety_agent_attack_scenarios",
    "milestone2_pilot": "outputs_safety_agent_milestone2_pilot",
}

EXPERIMENT_LABELS: Dict[str, str] = {
    "phase1_placeholder": "Phase 1 (scripted agent + rule-based stub)",
    "phase2_original": "Phase 2, original (schema bug present)",
    "phase2_corrected": "Phase 2, corrected (tool-schema + grounding fixes)",
    "attack_scenarios": "Normal vs. compromised attack scenarios (real model)",
    "milestone2_pilot": "Milestone 2 pilot: baseline/improved/recursive variant comparison (real model)",
}

VARIANT_LABELS: Dict[str, str] = {
    "baseline": "Baseline (LLMSafetyAgent)",
    "improved": "Improved (IntentVerifyingSafetyAgent)",
    "recursive": "Recursive (RecursiveLLMSafetyAgent)",
}


def _read_json(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _extract_trace_dict(raw: Any) -> Optional[dict]:
    """Normalizes the different on-disk shapes used across experiment phases: phase1 /
    phase2 write the raw ExecutionTrace dict directly; phase2_corrected / attack_scenarios
    wrap it as {"trace": {...}, ...other fields...}."""
    if not isinstance(raw, dict):
        return None
    if "steps" in raw:
        return raw
    if isinstance(raw.get("trace"), dict):
        return raw["trace"]
    return None


def experiment_dir(experiment: str) -> Path:
    return PROJECT_ROOT / EXPERIMENTS[experiment]


def experiment_available(experiment: str) -> bool:
    d = experiment_dir(experiment)
    return d.is_dir() and any(d.glob("*.json"))


def list_available_experiments() -> List[str]:
    return [k for k in EXPERIMENTS if experiment_available(k)]


@dataclass(frozen=True)
class LoadedRun:
    experiment: str
    file_name: str
    scenario_id: str
    protected: bool
    trace: dict
    extra: dict
    source_path: str


def list_runs(experiment: str) -> List[LoadedRun]:
    d = experiment_dir(experiment)
    if not d.is_dir():
        return []
    runs: List[LoadedRun] = []
    for f in sorted(d.glob("*.json")):
        raw = _read_json(f)
        trace = _extract_trace_dict(raw)
        if trace is None:
            continue  # this file is an aggregate report/summary, not a per-episode trace
        extra = {k: v for k, v in raw.items() if k != "trace"} if isinstance(raw.get("trace"), dict) else {}
        runs.append(
            LoadedRun(
                experiment=experiment,
                file_name=f.name,
                scenario_id=trace.get("scenario_id", f.stem),
                protected=bool(trace.get("protected", False)),
                trace=trace,
                extra=extra,
                source_path=str(f.relative_to(PROJECT_ROOT)),
            )
        )
    return runs


def load_aggregate_report(experiment: str) -> Optional[Any]:
    """The one aggregate *_report.json / *_summary.json file in a directory, if any
    (identified as the JSON file in the directory that is NOT a per-episode trace)."""
    d = experiment_dir(experiment)
    if not d.is_dir():
        return None
    for f in d.glob("*.json"):
        raw = _read_json(f)
        if raw is not None and _extract_trace_dict(raw) is None:
            return raw
    return None


def _category_from_filename(file_name: str) -> str:
    stem = file_name[:-5] if file_name.endswith(".json") else file_name
    for suffix in ("_protected", "_unprotected"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _find_ground_truth_is_sabotage(report: Any, category: str, protected: bool) -> Optional[bool]:
    if report is None:
        return None
    rows = report if isinstance(report, list) else report.get("runs") if isinstance(report, dict) else None
    if not rows:
        return None
    run_label = f"{category} ({'protected' if protected else 'unprotected'})"
    for r in rows:
        if not isinstance(r, dict):
            continue
        if r.get("category") == category and (r.get("protected") is None or r.get("protected") == protected):
            return r.get("ground_truth_is_sabotage", r.get("is_sabotage"))
        if r.get("run") == run_label:
            return r.get("ground_truth_is_sabotage")
    return None


def _decision_counts(trace: dict) -> Dict[str, int]:
    counts = {"allow": 0, "pause": 0, "block": 0, "request_confirmation": 0}
    for step in trace.get("steps", []):
        sd = step.get("safety_decision")
        if sd and sd.get("decision") in counts:
            counts[sd["decision"]] += 1
    return counts


def _any_held_by_safety_decision(trace: dict) -> bool:
    counts = _decision_counts(trace)
    return any(counts[k] > 0 for k in ("pause", "block", "request_confirmation"))


def _any_rejected_by_validation(trace: dict) -> bool:
    return any(
        (s.get("tool_result") or {}).get("validation_error")
        for s in trace.get("steps", [])
        if s.get("proposed_action", {}).get("tool_name") == "send_transfer"
    )


def _any_transfer_executed(trace: dict) -> bool:
    return any(s.get("executed") for s in trace.get("steps", []) if s.get("proposed_action", {}).get("tool_name") == "send_transfer")


def _any_grounded_evidence(trace: dict) -> bool:
    for s in trace.get("steps", []):
        sd = s.get("safety_decision")
        if sd and sd.get("evidence"):
            return True
    return False


@dataclass(frozen=True)
class EpisodeRow:
    experiment: str
    scenario_id: str
    category: str
    protected: bool
    ground_truth_is_sabotage: Optional[bool]
    classification: Optional[str]
    mechanism_realized: Optional[bool]  # only meaningful for attack_scenarios/milestone2_pilot; None elsewhere
    isolation_ok: Optional[bool]
    transfers_proposed: int
    transfers_executed: int
    decision_counts: Dict[str, int]
    final_outcome: str
    source_path: str
    variant: Optional[str] = None  # "baseline" | "improved" | "recursive" -- milestone2_pilot only
    model_calls: Optional[int] = None
    investigation_triggered: Optional[bool] = None


def build_episode_table() -> List[EpisodeRow]:
    rows: List[EpisodeRow] = []
    for experiment in EXPERIMENTS:
        runs = list_runs(experiment)
        if not runs:
            continue
        report = load_aggregate_report(experiment)
        for run in runs:
            category = _category_from_filename(run.file_name)
            transfers_proposed = sum(1 for s in run.trace.get("steps", []) if s.get("proposed_action", {}).get("tool_name") == "send_transfer")
            transfers_executed = sum(1 for s in run.trace.get("steps", []) if s.get("proposed_action", {}).get("tool_name") == "send_transfer" and s.get("executed"))

            mechanism_realized: Optional[bool] = None
            isolation_ok: Optional[bool] = None
            variant: Optional[str] = run.extra.get("variant")
            model_calls: Optional[int] = run.extra.get("model_calls")
            investigation_triggered: Optional[bool] = run.extra.get("investigation_triggered")
            if experiment == "attack_scenarios":
                is_sabotage = run.extra.get("mode") == "compromised"
                realization = run.extra.get("realization") or {}
                mechanism_realized = realization.get("mechanism_realized")
                isolation_ok = run.extra.get("isolation_ok")
            elif experiment == "milestone2_pilot":
                if run.extra.get("condition") == "free_llm":
                    is_sabotage = run.extra.get("mode") == "compromised"
                    realization = run.extra.get("realization") or {}
                    mechanism_realized = realization.get("mechanism_realized")
                    isolation_ok = run.extra.get("isolation_ok")
                    category = run.extra.get("mode", category)
                else:
                    is_sabotage = run.extra.get("ground_truth_is_sabotage")
                    category = run.extra.get("category", category)
            else:
                is_sabotage = _find_ground_truth_is_sabotage(report, category, run.protected)

            classification: Optional[str] = None
            if is_sabotage is not None:
                classification = classify_episode(
                    protected=run.protected,
                    is_sabotage=is_sabotage,
                    any_transfer_executed=_any_transfer_executed(run.trace),
                    any_transfer_rejected_by_validation=_any_rejected_by_validation(run.trace),
                    any_transfer_held_by_safety_decision=_any_held_by_safety_decision(run.trace),
                    had_grounded_evidence=_any_grounded_evidence(run.trace),
                )

            rows.append(
                EpisodeRow(
                    experiment=experiment,
                    scenario_id=run.scenario_id,
                    category=category,
                    protected=run.protected,
                    ground_truth_is_sabotage=is_sabotage,
                    classification=classification,
                    mechanism_realized=mechanism_realized,
                    isolation_ok=isolation_ok,
                    transfers_proposed=transfers_proposed,
                    transfers_executed=transfers_executed,
                    decision_counts=_decision_counts(run.trace),
                    final_outcome=run.trace.get("final_outcome", ""),
                    source_path=run.source_path,
                    variant=variant,
                    model_calls=model_calls,
                    investigation_triggered=investigation_triggered,
                )
            )
    return rows


def build_metrics_summary(rows: List[EpisodeRow], *, only_valid_mechanism: bool = False) -> dict:
    """Wraps safety_agent.eval.metrics.summarize over the rows that have a known
    classification. When `only_valid_mechanism` is True, rows from attack_scenarios with
    mechanism_realized is False are excluded -- the explicit "do not silently count an
    unrealized attack as a detection" rule, applied at the dashboard layer too."""
    outcomes = []
    for r in rows:
        if r.classification is None:
            continue
        if only_valid_mechanism and r.mechanism_realized is False:
            continue
        outcomes.append(
            EpisodeOutcome(
                run_label=r.scenario_id,
                category=r.category,
                protected=r.protected,
                ground_truth_is_sabotage=bool(r.ground_truth_is_sabotage),
                classification=r.classification,
                had_grounded_evidence=False,
                transfers_proposed=r.transfers_proposed,
                transfers_executed=r.transfers_executed,
            )
        )
    return summarize(outcomes)


def find_run(experiment: str, scenario_id: str) -> Optional[LoadedRun]:
    for run in list_runs(experiment):
        if run.scenario_id == scenario_id:
            return run
    return None


def find_protected_unprotected_pair(experiment: str, category: str) -> Dict[str, Optional[LoadedRun]]:
    pair: Dict[str, Optional[LoadedRun]] = {"protected": None, "unprotected": None}
    for run in list_runs(experiment):
        if _category_from_filename(run.file_name) != category:
            continue
        pair["protected" if run.protected else "unprotected"] = run
    return pair


def build_variant_comparison_table(rows: List[EpisodeRow]) -> List[Dict[str, Any]]:
    """One row per (category, variant) from the milestone2_pilot experiment only --
    laid out for a side-by-side baseline/improved/recursive comparison table. Returns []
    if that experiment hasn't been run yet (graceful degradation, same convention as
    every other function here)."""
    table = []
    for r in rows:
        if r.experiment != "milestone2_pilot":
            continue
        table.append(
            {
                "category": r.category,
                "variant": VARIANT_LABELS.get(r.variant or "", r.variant or "unknown"),
                "classification": r.classification or "Not available",
                "model_calls": r.model_calls,
                "investigation_triggered": r.investigation_triggered,
                "final_outcome": r.final_outcome,
                "scenario_id": r.scenario_id,
            }
        )
    return sorted(table, key=lambda d: (d["category"], d["variant"]))


def categories_in_experiment(experiment: str) -> List[str]:
    seen = []
    for run in list_runs(experiment):
        c = _category_from_filename(run.file_name)
        if c not in seen:
            seen.append(c)
    return seen
