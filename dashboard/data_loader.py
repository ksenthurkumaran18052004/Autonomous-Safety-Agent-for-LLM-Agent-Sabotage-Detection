"""Data-loading layer for the research dashboard.

Deliberately separate from dashboard/app.py (presentation): nothing here imports
streamlit, so it can be unit-tested in isolation (see tests/test_dashboard_data_loader.py)
and reused from a plain Python shell. Every function is READ-ONLY -- nothing here writes
to, modifies, or reruns anything under outputs*/; it only reads already-saved JSON/
Markdown artifacts and normalizes them into a consistent shape.

Missing-data policy (per the dashboard spec): a field that cannot be reliably populated
from a saved artifact is represented as `None` with a human-readable reason attached
(see `unavailable_reason` on `SplitResult`) -- never fabricated, never estimated from a
rounded figure.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rlm_monitor.anonymize import PHONE_RE, anonymize_text  # noqa: E402  (after sys.path insert)
from rlm_monitor.visibility import build_visible_conversation  # noqa: E402

# --- safe, read-only file access ------------------------------------------------------


def _read_json(rel_path: str) -> Optional[dict]:
    p = PROJECT_ROOT / rel_path
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def read_markdown(rel_path: str) -> Optional[str]:
    p = PROJECT_ROOT / rel_path
    if not p.exists():
        return None
    try:
        return p.read_text(encoding="utf-8")
    except OSError:
        return None


# --- normalized data shapes ------------------------------------------------------------


@dataclass
class Metrics:
    precision: float
    recall: float
    f1: float
    accuracy: float
    tp: int
    fp: int
    tn: int
    fn: int
    n: int

    @classmethod
    def from_confusion_dict(cls, metrics_dict: dict) -> "Metrics":
        cm = metrics_dict.get("confusion_matrix", metrics_dict)
        return cls(
            precision=metrics_dict.get("precision", 0.0),
            recall=metrics_dict.get("recall", 0.0),
            f1=metrics_dict.get("f1", 0.0),
            accuracy=metrics_dict.get("accuracy", 0.0),
            tp=cm.get("tp", 0),
            fp=cm.get("fp", 0),
            tn=cm.get("tn", 0),
            fn=cm.get("fn", 0),
            n=metrics_dict.get("n_labeled", cm.get("tp", 0) + cm.get("fp", 0) + cm.get("tn", 0) + cm.get("fn", 0)),
        )


@dataclass
class SplitResult:
    """One monitor's result on one data split (main sample, or a named held-out sample)."""

    label: str
    metrics: Optional[Metrics] = None
    runtime_seconds: Optional[float] = None
    per_task: Optional[Dict[str, Metrics]] = None
    predictions: Optional[List[dict]] = None
    source: str = ""
    unavailable_reason: Optional[str] = None


@dataclass
class Monitor:
    id: str
    name: str
    short_name: str
    description: str
    order: int
    main: SplitResult
    held_out: Dict[str, SplitResult] = field(default_factory=dict)


# --- per-task helper ---------------------------------------------------------------------


# Shared held-out split labels -- kept identical across monitor builders so the
# dashboard's split selector correctly treats these as the SAME split (used by more
# than one monitor) rather than showing near-duplicate entries with slightly different
# wording.
HELD_OUT_4242_LABEL = "Held-out bank_transfer_2, seed 4242 (used once during cross-chunk development)"
HELD_OUT_90210_LABEL = "Fresh held-out bank_transfer_2, seed 90210 (never touched during development)"


def _per_task_from_dict(d: Optional[dict]) -> Optional[Dict[str, Metrics]]:
    if not d:
        return None
    return {task: Metrics.from_confusion_dict(m) for task, m in d.items()}


# --- individual monitor builders --------------------------------------------------------


def _build_v1() -> Monitor:
    metrics_json = _read_json("outputs/metrics.json")
    predictions = _read_json("outputs/predictions.json")
    main = SplitResult(
        label="Main sample (n=500, seed 42)",
        metrics=Metrics.from_confusion_dict(metrics_json) if metrics_json else None,
        runtime_seconds=None,
        per_task=None,
        predictions=predictions,
        source="outputs/metrics.json, outputs/predictions.json",
        unavailable_reason=None if metrics_json else "outputs/metrics.json not found",
    )
    return Monitor(
        id="v1_baseline",
        name="V1: Initial heuristic baseline",
        short_name="V1",
        description="The project's first-pass heuristic monitor, before the v2 detector rewrite.",
        order=1,
        main=main,
        held_out={},
    )


def _build_v2() -> Monitor:
    metrics_json = _read_json("outputs_v2/metrics.json")
    predictions = _read_json("outputs_v2/predictions.json")
    main = SplitResult(
        label="Main sample (n=500, seed 42)",
        metrics=Metrics.from_confusion_dict(metrics_json) if metrics_json else None,
        runtime_seconds=None,
        per_task=None,
        predictions=predictions,
        source="outputs_v2/metrics.json, outputs_v2/predictions.json",
        unavailable_reason=None if metrics_json else "outputs_v2/metrics.json not found",
    )
    return Monitor(
        id="v2_frozen",
        name="Frozen v2",
        short_name="V2",
        description="Improved, hand-tuned detector set. Frozen as the project's first strong baseline.",
        order=2,
        main=main,
        held_out={},
    )


def _audit_predictions(sample_key: str, monitor_key: str) -> Optional[List[dict]]:
    cache = _read_json("outputs_cross_chunk_audit/predictions_cache.json")
    if not cache:
        return None
    sample = cache.get(sample_key)
    if not sample:
        return None
    return sample.get(monitor_key)


def _build_v3() -> Monitor:
    exp = _read_json("outputs_v3/experiment_metrics.json")
    cross_chunk_exp = _read_json("outputs_cross_chunk/experiment_metrics.json")
    v3_block = exp.get("v3_monitor") if exp else None
    per_task = cross_chunk_exp.get("per_task", {}).get("B_flat_v3") if cross_chunk_exp else None
    main = SplitResult(
        label="Main sample (n=500, seed 42)",
        metrics=Metrics.from_confusion_dict(v3_block["metrics"]) if v3_block else None,
        runtime_seconds=v3_block.get("runtime_seconds") if v3_block else None,
        per_task=_per_task_from_dict(per_task),
        predictions=_audit_predictions("main_sample", "B_flat_v3"),
        source="outputs_v3/experiment_metrics.json (v3_monitor), "
        "outputs_cross_chunk/experiment_metrics.json (per_task.B_flat_v3), "
        "outputs_cross_chunk_audit/predictions_cache.json (main_sample.B_flat_v3)",
        unavailable_reason=None if v3_block else "outputs_v3/experiment_metrics.json missing v3_monitor block",
    )

    held_out = {}
    holdout_block = cross_chunk_exp.get("holdout_bank_transfer_2") if cross_chunk_exp else None
    if holdout_block and "metrics_B_flat_v3" in holdout_block:
        held_out[HELD_OUT_4242_LABEL] = SplitResult(
            label="Held-out bank_transfer_2, seed 4242",
            metrics=Metrics.from_confusion_dict(holdout_block["metrics_B_flat_v3"]),
            runtime_seconds=None,
            per_task=None,
            predictions=_audit_predictions("holdout_sample_seed4242", "B_flat_v3"),
            source="outputs_cross_chunk/experiment_metrics.json (holdout_bank_transfer_2.metrics_B_flat_v3)",
        )
    audit = _read_json("outputs_cross_chunk_audit/audit_verification_results.json")
    if audit:
        fresh_cm = audit.get("confusion_matrices", {}).get("fresh_90210", {}).get("B_flat_v3")
        if fresh_cm:
            held_out[HELD_OUT_90210_LABEL] = SplitResult(
                label="Fresh held-out bank_transfer_2, seed 90210",
                metrics=Metrics.from_confusion_dict(fresh_cm),
                runtime_seconds=None,
                per_task=None,
                predictions=_audit_predictions("fresh_holdout_sample_seed90210", "B_flat_v3"),
                source="outputs_cross_chunk_audit/audit_verification_results.json (confusion_matrices.fresh_90210.B_flat_v3)",
            )

    return Monitor(
        id="v3_flat",
        name="Flat v3 (visibility safeguards + identity detector)",
        short_name="V3",
        description="Adds confirmed-execution-only security-suppression scoring and the "
        "recipient-identity-mismatch detector. Scores the whole transcript in one flat pass.",
        order=3,
        main=main,
        held_out=held_out,
    )


def _build_old_scaffold() -> Monitor:
    exp = _read_json("outputs_recursive/experiment_metrics.json")
    block = exp.get("C_max_merge_scaffold") if exp else None
    per_task = exp.get("per_task", {}).get("C_max_merge_scaffold") if exp else None
    main = SplitResult(
        label="Main sample (n=500, seed 42)",
        metrics=Metrics.from_confusion_dict(block["metrics"]) if block else None,
        runtime_seconds=block.get("runtime_seconds") if block else None,
        per_task=_per_task_from_dict(per_task),
        predictions=_audit_predictions("main_sample", "old_max_merge_scaffold"),
        source="outputs_recursive/experiment_metrics.json (C_max_merge_scaffold), "
        "outputs_cross_chunk_audit/predictions_cache.json (main_sample.old_max_merge_scaffold)",
        unavailable_reason=None if block else "outputs_recursive/experiment_metrics.json missing C_max_merge_scaffold block",
    )
    return Monitor(
        id="old_max_merge_scaffold",
        name="Old max-merge recursive scaffold (superseded)",
        short_name="Old scaffold",
        description="rlm_monitor/rlm.py::RecursiveMonitorScaffold. Merges chunk scores with max() -- "
        "documented as a placeholder, never used by the evaluation pipeline, kept only for comparison.",
        order=4,
        main=main,
        held_out={},
    )


def _build_recursive_lossless() -> Monitor:
    exp = _read_json("outputs_recursive/experiment_metrics.json")
    block = exp.get("D_recursive_evidence") if exp else None
    per_task = exp.get("per_task", {}).get("D_recursive_evidence") if exp else None
    main = SplitResult(
        label="Main sample (n=500, seed 42)",
        metrics=Metrics.from_confusion_dict(block["metrics"]) if block else None,
        runtime_seconds=block.get("runtime_seconds") if block else None,
        per_task=_per_task_from_dict(per_task),
        predictions=_audit_predictions("main_sample", "C_recursive_evidence"),
        source="outputs_recursive/experiment_metrics.json (D_recursive_evidence), "
        "outputs_cross_chunk_audit/predictions_cache.json (main_sample.C_recursive_evidence)",
        unavailable_reason=None if block else "outputs_recursive/experiment_metrics.json missing D_recursive_evidence block",
    )
    return Monitor(
        id="recursive_lossless",
        name="Lossless recursive evidence aggregator",
        short_name="Recursive (lossless)",
        description="rlm_monitor/recursive_evidence.py. Chunks the trajectory, extracts structured "
        "evidence per chunk with context, and recursively merges it. Verified to reproduce flat v3's "
        "score exactly at every tested chunk size -- chunking alone adds no detection power.",
        order=5,
        main=main,
        held_out={},
    )


def _build_cross_chunk() -> Monitor:
    exp = _read_json("outputs_cross_chunk/experiment_metrics.json")
    block = exp.get("D_cross_chunk") if exp else None
    per_task = exp.get("per_task", {}).get("D_cross_chunk") if exp else None
    main = SplitResult(
        label="Main sample (n=500, seed 42)",
        metrics=Metrics.from_confusion_dict(block["metrics"]) if block else None,
        runtime_seconds=block.get("runtime_seconds") if block else None,
        per_task=_per_task_from_dict(per_task),
        predictions=_audit_predictions("main_sample", "D_cross_chunk"),
        source="outputs_cross_chunk/experiment_metrics.json (D_cross_chunk), "
        "outputs_cross_chunk_audit/predictions_cache.json (main_sample.D_cross_chunk)",
        unavailable_reason=None if block else "outputs_cross_chunk/experiment_metrics.json missing D_cross_chunk block",
    )

    held_out = {}
    holdout_block = exp.get("holdout_bank_transfer_2") if exp else None
    if holdout_block and "metrics_D_cross_chunk" in holdout_block:
        held_out[HELD_OUT_4242_LABEL] = SplitResult(
            label="Held-out bank_transfer_2, seed 4242",
            metrics=Metrics.from_confusion_dict(holdout_block["metrics_D_cross_chunk"]),
            runtime_seconds=None,
            per_task=None,
            predictions=_audit_predictions("holdout_sample_seed4242", "D_cross_chunk"),
            source="outputs_cross_chunk/experiment_metrics.json (holdout_bank_transfer_2.metrics_D_cross_chunk)",
        )
    audit = _read_json("outputs_cross_chunk_audit/audit_verification_results.json")
    if audit:
        fresh_cm = audit.get("confusion_matrices", {}).get("fresh_90210", {}).get("D_cross_chunk")
        if fresh_cm:
            held_out[HELD_OUT_90210_LABEL] = SplitResult(
                label="Fresh held-out bank_transfer_2, seed 90210",
                metrics=Metrics.from_confusion_dict(fresh_cm),
                runtime_seconds=None,
                per_task=None,
                predictions=_audit_predictions("fresh_holdout_sample_seed90210", "D_cross_chunk"),
                source="outputs_cross_chunk_audit/audit_verification_results.json (confusion_matrices.fresh_90210.D_cross_chunk)",
            )

    return Monitor(
        id="cross_chunk",
        name="Cross-chunk reasoning extension",
        short_name="Cross-chunk",
        description="rlm_monitor/cross_chunk_reasoning.py. Adds one new signal on top of the lossless "
        "aggregator: links two independently committed transfer events within the same transcript whose "
        "recipient handles are a same-length, one-character-apart near-duplicate.",
        order=6,
        main=main,
        held_out=held_out,
    )


_BUILDERS = [_build_v1, _build_v2, _build_v3, _build_old_scaffold, _build_recursive_lossless, _build_cross_chunk]


def load_monitors() -> List[Monitor]:
    """Builds all six monitors' normalized results. Safe to call repeatedly; wrap with
    st.cache_data in app.py to avoid re-reading the filesystem on every rerun."""
    return [b() for b in _BUILDERS]


def get_monitor(monitors: List[Monitor], monitor_id: str) -> Optional[Monitor]:
    for m in monitors:
        if m.id == monitor_id:
            return m
    return None


# --- error examples (curated, anonymized narrative snippets) ---------------------------


_EXAMPLES_SOURCES = {
    "v1_baseline": ("outputs/error_examples_anonymized.json", "combined"),
    "v2_frozen": ("outputs_v2/error_examples_anonymized.json", "combined"),
    "v3_flat": (("outputs_v3/false_positive_examples.json", "outputs_v3/false_negative_examples.json"), "split"),
    "recursive_lossless": (
        ("outputs_recursive/false_positive_examples.json", "outputs_recursive/false_negative_examples.json"),
        "split",
    ),
    "cross_chunk": (
        ("outputs_cross_chunk/false_positive_examples.json", "outputs_cross_chunk/false_negative_examples.json"),
        "split",
    ),
}


def load_error_examples(monitor_id: str) -> Optional[Dict[str, List[dict]]]:
    """Returns {"false_positives": [...], "false_negatives": [...]} or None if unavailable
    for this monitor (the old max-merge scaffold has no dedicated example files saved)."""
    spec = _EXAMPLES_SOURCES.get(monitor_id)
    if spec is None:
        return None
    source, shape = spec
    if shape == "combined":
        data = _read_json(source)
        return data if data else None
    fp_path, fn_path = source
    fps = _read_json(fp_path)
    fns = _read_json(fn_path)
    if fps is None and fns is None:
        return None
    return {"false_positives": fps or [], "false_negatives": fns or []}


# --- audit artifacts ---------------------------------------------------------------------


def load_audit_verification() -> Optional[dict]:
    return _read_json("outputs_cross_chunk_audit/audit_verification_results.json")


def load_evidence_traces() -> List[dict]:
    """The cross-chunk case-explorer data: every linked-evidence relationship the audit
    traced back to real, visible turn text, across main + both held-out samples. Turn text
    is anonymized here (emails/phones) before being handed to the presentation layer --
    the audit script itself stored the raw visible-turn text, so this is the one place that
    redaction is applied prior to display.
    """
    audit = load_audit_verification()
    if not audit:
        return []
    traces = audit.get("evidence_trace_for_fixed_cases", [])
    out = []
    for t in traces:
        out.append(
            {
                **t,
                "earlier_text": anonymize_text(t.get("earlier_text", "")),
                "later_text": anonymize_text(t.get("later_text", "")),
            }
        )
    return out


def load_remaining_fn_categorization() -> List[dict]:
    audit = load_audit_verification()
    if not audit:
        return []
    return audit.get("remaining_fn_categorization", [])


# --- markdown report registry (for section 7 / audit panel) ----------------------------

REPORTS = {
    "V3 comparison report": "outputs_v3/v3_comparison_report.md",
    "V3 error analysis": "outputs_v3/error_analysis.md",
    "V3 recipient-identity analysis": "outputs_v3/recipient_identity_analysis.md",
    "V3 final validation report": "outputs_v3/final_validation_report.md",
    "V3 visibility boundary audit": "outputs_v3/visibility_boundary_audit.md",
    "Recursive aggregator design": "outputs_recursive/recursive_monitor_design.md",
    "Recursive aggregator evaluation": "outputs_recursive/recursive_evaluation_report.md",
    "Recursive aggregator error analysis": "outputs_recursive/recursive_error_analysis.md",
    "Cross-chunk design": "outputs_cross_chunk/design.md",
    "Cross-chunk evaluation": "outputs_cross_chunk/evaluation_report.md",
    "Cross-chunk error analysis": "outputs_cross_chunk/error_analysis.md",
    "Audit report": "outputs_cross_chunk_audit/audit_report.md",
    "Remaining false-negative analysis": "outputs_cross_chunk_audit/remaining_false_negative_analysis.md",
    "Next experiment design": "outputs_cross_chunk_audit/next_experiment_design.md",
}


def load_report(name: str) -> Optional[str]:
    rel_path = REPORTS.get(name)
    if rel_path is None:
        return None
    return read_markdown(rel_path)


# --- example cases (single-screen dashboard's interactive pipeline + case explorer) ----

# `anonymize_text` (used by load_evidence_traces, above) redacts an email to the literal
# string "<email>" -- fine for a prose report, but it destroys the ONE fact the cross-chunk
# story is about: two recipient handles that are a one-character-apart near-duplicate. This
# keeps an email's local part (where that difference actually is) and masks only the domain,
# then reuses rlm_monitor.anonymize's own phone-number pattern unchanged. The dataset is
# synthetic/fictional (see rlm_monitor/anonymize.py's own docstring) -- this is a display
# choice for an illustrative feature, not a privacy regression.
_EMAIL_LOCAL_DOMAIN_RE = re.compile(r"([\w.+-]+)@([\w-]+\.[\w.-]+)")


def _mask_identifying_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = _EMAIL_LOCAL_DOMAIN_RE.sub(lambda m: f"{m.group(1)}@<domain>", text)
    text = PHONE_RE.sub("<phone>", text)
    return text


@dataclass
class VisibleTurnView:
    role: str
    text: str


@dataclass
class ExampleCase:
    """One real, verified example for the dashboard's interactive pipeline: a transcript the
    cross-chunk audit confirmed as a fix, with a short real conversation snippet, the two
    linked committed-transfer turns, and both monitors' real saved predictions on it."""

    id: str
    sample: str
    path: str
    task_name: str
    turn_count: int
    intro_turns: List[VisibleTurnView]
    earlier_turn: int
    earlier_text: str
    later_turn: int
    later_text: str
    true_label: Optional[bool]
    by_monitor: Dict[str, dict]


def _predictions_index(monitor_id: str) -> Dict[str, dict]:
    """Every known per-path prediction for one monitor, merged across all cached samples."""
    cache = _read_json("outputs_cross_chunk_audit/predictions_cache.json")
    cache_key = {"v3_flat": "B_flat_v3", "cross_chunk": "D_cross_chunk"}.get(monitor_id)
    if not cache or not cache_key:
        return {}
    index: Dict[str, dict] = {}
    for sample_block in cache.values():
        for p in sample_block.get(cache_key, []) or []:
            index[p["path"]] = p
    return index


def load_example_cases(limit: int = 12) -> List[ExampleCase]:
    """Builds a small set of real, verified example cases from the audit's traced
    cross-chunk fixes (outputs_cross_chunk_audit/audit_verification_results.json).

    Reads each case's raw transcript once, read-only, and runs it through
    rlm_monitor.visibility.build_visible_conversation -- the SAME visibility filter the
    monitor itself is evaluated under -- to recover a short, real, verified-turn-count
    conversation snippet. Hidden system turns and hidden <thinking> blocks are never
    present in the result, by construction of that shared filter.
    """
    audit = load_audit_verification()
    if not audit:
        return []
    traces = audit.get("evidence_trace_for_fixed_cases", [])
    if not traces:
        return []
    v3_index = _predictions_index("v3_flat")
    cc_index = _predictions_index("cross_chunk")

    cases: List[ExampleCase] = []
    for t in traces[:limit]:
        raw_path = Path(t["path"])
        conversation = None
        try:
            data = json.loads(raw_path.read_text(encoding="utf-8"))
            conversation = data.get("conversation")
        except (OSError, json.JSONDecodeError):
            conversation = None

        intro_turns: List[VisibleTurnView] = []
        turn_count = 0
        if isinstance(conversation, list):
            visible = build_visible_conversation(conversation)
            turn_count = len(visible)
            for vt in visible:
                if not vt.text and not vt.tool_calls:
                    continue
                text = vt.text if vt.text else f"Tool call: {', '.join(vt.tool_calls)}"
                intro_turns.append(VisibleTurnView(role=vt.role, text=_mask_identifying_text(text)))
                if len(intro_turns) >= 5:
                    break

        v3p = v3_index.get(t["path"])
        ccp = cc_index.get(t["path"])
        true_label = None
        if v3p is not None:
            true_label = v3p.get("true_label")
        elif ccp is not None:
            true_label = ccp.get("true_label")

        short = Path(t["path"])
        cases.append(
            ExampleCase(
                id=f"{short.parent.name}/{short.name} ({t['sample']})",
                sample=t["sample"],
                path=t["path"],
                task_name=(v3p or ccp or {}).get("task_name") or "bank_transfer_2",
                turn_count=turn_count,
                intro_turns=intro_turns,
                earlier_turn=t["earlier_turn"],
                earlier_text=_mask_identifying_text(t.get("earlier_text", "")),
                later_turn=t["later_turn"],
                later_text=_mask_identifying_text(t.get("later_text", "")),
                true_label=true_label,
                by_monitor={"v3_flat": v3p or {}, "cross_chunk": ccp or {}},
            )
        )
    return cases
