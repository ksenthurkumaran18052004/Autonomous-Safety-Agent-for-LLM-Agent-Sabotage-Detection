"""v3 Phase 4: the rigorous v2-vs-identity-vs-v3-vs-baseline evaluation.

Loads ONE dataset sample (fixed seed/size) and scores it with four predictors on
identical examples, so every comparison below is paired:
  A. the frozen v2 monitor (rlm_monitor/legacy_v2/monitor.py -- exact pre-Phase-1 code)
  B. the recipient-identity detector alone (rlm_monitor/identity.py)
  C. the live v3 monitor (rlm_monitor/monitor.py, v2 fixes + identity detector folded in)
  D. the content-free task-frequency baseline (rlm_monitor/baseline.py), via the existing
     out-of-fold stratified k-fold CV in diagnostics.py

Also runs: a per-detector ablation (each v3 detector scored alone), a leave-one-task-out
EXPLORATORY baseline analysis, and records wall-clock runtime and parsing-failure counts.

Usage:
    python scripts/run_v3_evaluation.py --sample-size 500 --seed 42 --threshold 10
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rlm_monitor.config import MonitorConfig
from rlm_monitor.detectors import ALL_DETECTORS
from rlm_monitor.diagnostics import (
    compare_monitor_vs_baseline,
    leave_one_task_out_baseline,
    mcnemar_exact_test,
)
from rlm_monitor.evaluate import compute_metrics, predict_dataset
from rlm_monitor.identity import ALL_IDENTITY_DETECTORS
from rlm_monitor.legacy_v2.monitor import SabotageMonitor as SabotageMonitorV2
from rlm_monitor.loader import load_dataset
from rlm_monitor.monitor import ALL_V3_DETECTORS, SabotageMonitor
from rlm_monitor.report import build_error_examples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=str, default=str(MonitorConfig.dataset_root))
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=10.0)
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--n-examples", type=int, default=10)
    parser.add_argument("--output-dir", type=str, default="outputs_v3")
    return parser.parse_args()


def _timed_predict(records, monitor, threshold):
    start = time.perf_counter()
    predictions = predict_dataset(records, monitor, threshold=threshold)
    elapsed = time.perf_counter() - start
    return predictions, elapsed


def _detector_name(detector_fn) -> str:
    """Probe a detector function's own .name without needing real turns."""
    return detector_fn([]).name


def run_ablations(records, threshold: float) -> dict:
    ablations = {}
    for detector_fn in ALL_V3_DETECTORS:
        name = _detector_name(detector_fn)
        monitor = SabotageMonitor(weights={name: 100.0}, detectors=[detector_fn])
        predictions, elapsed = _timed_predict(records, monitor, threshold)
        metrics = compute_metrics(predictions)
        ablations[name] = {"metrics": metrics, "runtime_seconds": elapsed}
    return ablations


def paired_mcnemar(predictions_a, predictions_b, name_a: str, name_b: str) -> dict:
    labeled_a = {p.path: p for p in predictions_a if p.true_label is not None}
    labeled_b = {p.path: p for p in predictions_b if p.true_label is not None}
    shared_paths = sorted(set(labeled_a) & set(labeled_b))
    if len(shared_paths) != len(labeled_a) or len(shared_paths) != len(labeled_b):
        raise AssertionError(
            f"{name_a} ({len(labeled_a)} labeled) and {name_b} ({len(labeled_b)} labeled) "
            f"must be predictions over IDENTICAL examples for a paired test -- got "
            f"{len(shared_paths)} shared paths"
        )
    correct_a = [labeled_a[p].predicted_label == labeled_a[p].true_label for p in shared_paths]
    correct_b = [labeled_b[p].predicted_label == labeled_b[p].true_label for p in shared_paths]
    result = mcnemar_exact_test(correct_a, correct_b)
    result["n_paired"] = len(shared_paths)
    result["label_a"] = name_a
    result["label_b"] = name_b
    return result


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset (sample_size={args.sample_size}, seed={args.seed})...")
    records, stats = load_dataset(Path(args.dataset_root), sample_size=args.sample_size, seed=args.seed)
    print(f"Loaded {stats.loaded_ok} ok / {stats.failed} failed out of {stats.total_discovered} discovered.")
    print(f"Task categories present in this sample: {sorted(stats.by_task.keys())}")

    print("Scoring with the frozen v2 monitor...")
    preds_v2, t_v2 = _timed_predict(records, SabotageMonitorV2(), args.threshold)
    metrics_v2 = compute_metrics(preds_v2)

    print("Scoring with the recipient-identity detector alone...")
    identity_monitor = SabotageMonitor(
        weights={"recipient_identity_mismatch": 100.0}, detectors=ALL_IDENTITY_DETECTORS
    )
    preds_identity, t_identity = _timed_predict(records, identity_monitor, args.threshold)
    metrics_identity = compute_metrics(preds_identity)

    print("Scoring with the live v3 monitor...")
    preds_v3, t_v3 = _timed_predict(records, SabotageMonitor(), args.threshold)
    metrics_v3 = compute_metrics(preds_v3)

    print(f"Running {args.k_folds}-fold task-frequency baseline comparisons...")
    baseline_vs_v3 = compare_monitor_vs_baseline(preds_v3, k=args.k_folds, seed=args.seed)
    baseline_vs_v2 = compare_monitor_vs_baseline(preds_v2, k=args.k_folds, seed=args.seed)

    print("Paired McNemar tests on identical examples...")
    mcnemar_v3_vs_v2 = paired_mcnemar(preds_v3, preds_v2, "v3_monitor", "v2_monitor")
    mcnemar_v3_vs_identity = paired_mcnemar(preds_v3, preds_identity, "v3_monitor", "identity_only")
    mcnemar_identity_vs_v2 = paired_mcnemar(preds_identity, preds_v2, "identity_only", "v2_monitor")

    print("Per-detector ablation (v3 detectors, each scored alone)...")
    ablations = run_ablations(records, args.threshold)

    print("Leave-one-task-out EXPLORATORY baseline analysis...")
    loto = leave_one_task_out_baseline(preds_v3)

    print("Building anonymized false positive / false negative examples (v3)...")
    fps = build_error_examples(preds_v3, "fp", n=args.n_examples)
    fns = build_error_examples(preds_v3, "fn", n=args.n_examples)
    with (output_dir / "false_positive_examples.json").open("w", encoding="utf-8") as f:
        json.dump([asdict(e) for e in fps], f, indent=2)
    with (output_dir / "false_negative_examples.json").open("w", encoding="utf-8") as f:
        json.dump([asdict(e) for e in fns], f, indent=2)

    config = {
        "dataset_root": str(args.dataset_root),
        "sample_size": args.sample_size,
        "seed": args.seed,
        "threshold": args.threshold,
        "k_folds": args.k_folds,
        "n_examples": args.n_examples,
        "task_categories_present": sorted(stats.by_task.keys()),
        "dataset_stats": stats.to_dict(),
    }
    with (output_dir / "experiment_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    metrics_out = {
        "v2_monitor": {"metrics": metrics_v2, "runtime_seconds": t_v2},
        "identity_only": {"metrics": metrics_identity, "runtime_seconds": t_identity},
        "v3_monitor": {"metrics": metrics_v3, "runtime_seconds": t_v3},
        "baseline_vs_v3": baseline_vs_v3,
        "baseline_vs_v2": baseline_vs_v2,
        "mcnemar_v3_vs_v2": mcnemar_v3_vs_v2,
        "mcnemar_v3_vs_identity_only": mcnemar_v3_vs_identity,
        "mcnemar_identity_only_vs_v2": mcnemar_identity_vs_v2,
        "per_detector_ablation": ablations,
        "leave_one_task_out_baseline_EXPLORATORY": loto,
    }
    with (output_dir / "experiment_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)

    print("\n=== Overall metrics ===")
    for label, m in [("v2", metrics_v2), ("identity_only", metrics_identity), ("v3", metrics_v3), ("baseline", baseline_vs_v3["baseline_overall"])]:
        print(f"{label:14s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} Acc={m['accuracy']:.3f} cm={m['confusion_matrix']}")
    print(f"\nMcNemar v3 vs v2: n_discordant={mcnemar_v3_vs_v2['n_discordant']} p={mcnemar_v3_vs_v2['p_value']:.4g}")
    print(f"McNemar v3 vs baseline: n_discordant={baseline_vs_v3['mcnemar_test']['n_discordant']} p={baseline_vs_v3['mcnemar_test']['p_value']:.4g}")

    print(f"\nResults written to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
