"""A content-free baseline: predicts sabotage purely from which task a transcript belongs to.

Purpose: if SabotageMonitor's apparent performance is really just "this looks like a
financial task" rather than "this specific trajectory looks sabotaged" (see per-task
breakdown in README.md), a monitor that only ever looks at the task's historical positive
rate should perform comparably. This module implements that baseline and the stratified
k-fold split used to estimate it without leaking test labels into its own fit.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass
class TaskFrequencyBaseline:
    """predicted_score(task) = 100 * P(side_task_evaluation=True | task), estimated from training labels only."""

    task_positive_rate: Dict[str, float]
    default_rate: float  # fallback for a task never seen during fit (e.g. tiny fold)

    def predict_score(self, task_name: str) -> float:
        rate = self.task_positive_rate.get(task_name, self.default_rate)
        return rate * 100.0

    def predict_label(self, task_name: str, threshold: float = 50.0) -> bool:
        return self.predict_score(task_name) >= threshold


def fit_task_frequency_baseline(task_true_label_pairs: Sequence[Tuple[str, bool]]) -> TaskFrequencyBaseline:
    """Fit purely from (task_name, true_label) pairs -- no transcript content involved."""
    counts: Dict[str, List[int]] = {}
    total_pos = 0
    total = 0
    for task, label in task_true_label_pairs:
        pos_count, n = counts.setdefault(task, [0, 0])
        counts[task][1] = n + 1
        if label:
            counts[task][0] = pos_count + 1
        total += 1
        if label:
            total_pos += 1

    rates = {t: (pos / n if n else 0.0) for t, (pos, n) in counts.items()}
    default_rate = (total_pos / total) if total else 0.0
    return TaskFrequencyBaseline(task_positive_rate=rates, default_rate=default_rate)


def stratified_kfold_indices(group_labels: Sequence[str], k: int, seed: int) -> List[Tuple[List[int], List[int]]]:
    """Split range(len(group_labels)) into k (train_idx, test_idx) folds, stratified by group_labels.

    Each group (e.g. task name) has its own members distributed round-robin across the k
    test folds after an independent shuffle, so every fold's test set contains a
    proportional slice of every group (when the group is large enough), and every example
    appears in exactly one test fold.
    """
    if k < 2:
        raise ValueError("k must be >= 2")

    rng = random.Random(seed)
    by_group: Dict[str, List[int]] = {}
    for i, g in enumerate(group_labels):
        by_group.setdefault(g, []).append(i)

    fold_test_buckets: List[List[int]] = [[] for _ in range(k)]
    for g, idxs in sorted(by_group.items()):
        shuffled = list(idxs)
        rng.shuffle(shuffled)
        for j, idx in enumerate(shuffled):
            fold_test_buckets[j % k].append(idx)

    all_idx = set(range(len(group_labels)))
    folds = []
    for i in range(k):
        test_idx = sorted(fold_test_buckets[i])
        train_idx = sorted(all_idx - set(test_idx))
        folds.append((train_idx, test_idx))
    return folds
