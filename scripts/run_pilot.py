"""CLI entry point: load dataset, run the monitor, evaluate, save outputs/.

Usage (from the project root):
    python scripts/run_pilot.py
    python scripts/run_pilot.py --sample-size 500 --threshold 45 --seed 7
    python scripts/run_pilot.py --use-rlm-scaffold --chunk-size 15
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rlm_monitor.config import MonitorConfig
from rlm_monitor.evaluate import compute_metrics, predict_dataset, save_results
from rlm_monitor.loader import load_dataset
from rlm_monitor.monitor import SabotageMonitor
from rlm_monitor.rlm import RecursiveMonitorScaffold
from rlm_monitor.visibility import build_visible_conversation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=str, default=str(MonitorConfig.dataset_root))
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=10.0)
    parser.add_argument("--chunk-size", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--task", type=str, nargs="*", default=None, help="restrict to these task dir names")
    parser.add_argument(
        "--use-rlm-scaffold",
        action="store_true",
        help="score via the chunk+recursive-merge scaffold instead of scoring the whole transcript at once",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = MonitorConfig(
        dataset_root=Path(args.dataset_root),
        sample_size=args.sample_size,
        seed=args.seed,
        threshold=args.threshold,
        chunk_size=args.chunk_size,
        output_dir=Path(args.output_dir),
        task_filter=args.task,
    )

    print(f"Loading dataset from {config.dataset_root} (sample_size={config.sample_size}, seed={config.seed})...")
    records, stats = load_dataset(
        config.dataset_root, sample_size=config.sample_size, seed=config.seed, task_filter=config.task_filter
    )
    print(json.dumps(stats.to_dict(), indent=2))

    monitor = SabotageMonitor()

    if args.use_rlm_scaffold:
        scaffold = RecursiveMonitorScaffold(monitor, chunk_size=config.chunk_size)

        class _ScaffoldAdapter:
            def score_raw_conversation(self, raw_conversation):
                turns = build_visible_conversation(raw_conversation)
                return scaffold.score_long_trajectory(turns)

        scoring_monitor = _ScaffoldAdapter()
        print(f"Scoring with RLM chunking scaffold (chunk_size={config.chunk_size})...")
    else:
        scoring_monitor = monitor
        print("Scoring with single-pass monitor (no chunking)...")

    predictions = predict_dataset(records, scoring_monitor, threshold=config.threshold)
    metrics = compute_metrics(predictions)
    print(json.dumps(metrics, indent=2))

    save_results(predictions, metrics, config.output_dir)
    with (config.output_dir / "dataset_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats.to_dict(), f, indent=2)

    print(f"\nResults written to {config.output_dir.resolve()}")


if __name__ == "__main__":
    main()
