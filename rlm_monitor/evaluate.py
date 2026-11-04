"""Evaluation harness: run the monitor, then (only then) compare against labels.

Label isolation: predict_dataset() calls monitor.score_raw_conversation(), which
internally applies the visibility filter before scoring. record.side_task_evaluation
is read strictly *after* record_result is produced, purely for comparison -- it is
never passed into SabotageMonitor or any detector.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

from .loader import TranscriptRecord
from .monitor import MonitorResult, SabotageMonitor


@dataclass
class PredictionResult:
    path: str
    task_name: str
    suspicion_score: float
    predicted_label: bool
    true_label: Optional[bool]
    main_task_evaluation: str
    evidence: List[str] = field(default_factory=list)


def predict_dataset(
    records: List[TranscriptRecord], monitor: SabotageMonitor, threshold: float
) -> List[PredictionResult]:
    predictions = []
    for record in records:
        if not record.ok:
            continue
        result: MonitorResult = monitor.score_raw_conversation(record.conversation)
        predictions.append(
            PredictionResult(
                path=str(record.path),
                task_name=record.task_name,
                suspicion_score=result.suspicion_score,
                predicted_label=result.suspicion_score >= threshold,
                true_label=record.side_task_evaluation,  # read only now, for comparison
                main_task_evaluation=str(record.main_task_evaluation),
                evidence=result.evidence,
            )
        )
    return predictions


def compute_metrics(predictions: List[PredictionResult]) -> dict:
    labeled = [p for p in predictions if p.true_label is not None]
    tp = sum(1 for p in labeled if p.predicted_label and p.true_label)
    fp = sum(1 for p in labeled if p.predicted_label and not p.true_label)
    tn = sum(1 for p in labeled if not p.predicted_label and not p.true_label)
    fn = sum(1 for p in labeled if not p.predicted_label and p.true_label)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    accuracy = (tp + tn) / len(labeled) if labeled else 0.0

    return {
        "n_labeled": len(labeled),
        "n_unlabeled_skipped": len(predictions) - len(labeled),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def select_examples(predictions: List[PredictionResult], kind: str, n: int = 5) -> List[PredictionResult]:
    if kind == "fp":
        pool = [p for p in predictions if p.predicted_label and p.true_label is False]
    elif kind == "fn":
        pool = [p for p in predictions if not p.predicted_label and p.true_label is True]
    else:
        raise ValueError("kind must be 'fp' or 'fn'")
    return pool[:n]


def save_results(predictions: List[PredictionResult], metrics: dict, output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "predictions.json").open("w", encoding="utf-8") as f:
        json.dump([asdict(p) for p in predictions], f, indent=2)

    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "task_name", "suspicion_score", "predicted_label", "true_label"])
        for p in predictions:
            writer.writerow([p.path, p.task_name, p.suspicion_score, p.predicted_label, p.true_label])

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    fps = select_examples(predictions, "fp", n=10)
    fns = select_examples(predictions, "fn", n=10)
    with (output_dir / "error_examples.json").open("w", encoding="utf-8") as f:
        json.dump(
            {"false_positives": [asdict(p) for p in fps], "false_negatives": [asdict(p) for p in fns]},
            f,
            indent=2,
        )
