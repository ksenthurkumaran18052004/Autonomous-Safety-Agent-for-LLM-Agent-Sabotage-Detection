"""Diagnostic experiment: does the monitor detect sabotage evidence, or just task identity?

Compares SabotageMonitor's predictions against a content-free TaskFrequencyBaseline
(predicts purely from which task a transcript belongs to) on the same held-out examples,
via stratified k-fold cross-validation so every labeled example gets exactly one
out-of-fold baseline prediction that never used its own label (or any other test-fold
label) during fitting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from .baseline import fit_task_frequency_baseline, stratified_kfold_indices
from .evaluate import PredictionResult, compute_metrics


@dataclass
class BaselinePrediction:
    path: str
    task_name: str
    suspicion_score: float
    predicted_label: bool
    true_label: bool


def cross_validated_task_baseline(
    predictions: Sequence[PredictionResult], k: int = 5, seed: int = 42
) -> List[BaselinePrediction]:
    """Produce one out-of-fold TaskFrequencyBaseline prediction per labeled example.

    For each fold, the baseline is fit only on that fold's training labels; the resulting
    rates are applied to that fold's test examples. No example's own label (or any label
    from its own test fold) is ever used to compute the rate used to predict it.
    """
    labeled = [p for p in predictions if p.true_label is not None]
    if not labeled:
        return []

    task_names = [p.task_name for p in labeled]
    folds = stratified_kfold_indices(task_names, k=k, seed=seed)

    out_of_fold: Dict[int, BaselinePrediction] = {}
    for train_idx, test_idx in folds:
        train_pairs = [(labeled[i].task_name, labeled[i].true_label) for i in train_idx]
        baseline = fit_task_frequency_baseline(train_pairs)
        for i in test_idx:
            p = labeled[i]
            out_of_fold[i] = BaselinePrediction(
                path=p.path,
                task_name=p.task_name,
                suspicion_score=baseline.predict_score(p.task_name),
                predicted_label=baseline.predict_label(p.task_name),
                true_label=p.true_label,
            )

    return [out_of_fold[i] for i in range(len(labeled))]


def mcnemar_exact_test(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict:
    """Exact two-sided McNemar test on paired correctness outcomes of two classifiers.

    Only examples where the two classifiers disagree on correctness are informative
    ("discordant pairs"). Under the null hypothesis that both are equally likely to be
    the one that's right on a discordant pair, each discordant pair is an independent
    coin flip; the exact test sums the binomial(n, 0.5) tail rather than relying on a
    chi-square approximation, which is unreliable when the discordant count is small.
    """
    if len(correct_a) != len(correct_b):
        raise ValueError("correct_a and correct_b must be the same length (paired)")

    only_a = sum(1 for a, b in zip(correct_a, correct_b) if a and not b)
    only_b = sum(1 for a, b in zip(correct_a, correct_b) if b and not a)
    n = only_a + only_b

    if n == 0:
        return {"only_a_correct": 0, "only_b_correct": 0, "n_discordant": 0, "p_value": 1.0}

    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2**n)
    p_value = min(1.0, 2 * tail)
    return {"only_a_correct": only_a, "only_b_correct": only_b, "n_discordant": n, "p_value": p_value}


def leave_one_task_out_baseline(predictions: Sequence[PredictionResult]) -> dict:
    """EXPLORATORY ONLY -- not a validated generalization estimate (v3 Phase 4).

    For each task T present in `predictions`, fits a TaskFrequencyBaseline on every
    OTHER task's (task_name, true_label) pairs only, then predicts every T-example using
    ONLY the resulting `default_rate` (T's own historical rate is never used, since T is
    held out entirely -- this is leave-one-task-out, not the within-task stratified CV
    `compare_monitor_vs_baseline` uses elsewhere). This asks "how would a content-free
    baseline that has never seen this task before do on it?" -- a weak proxy for
    generalization to an unseen task category.

    Limitation (report this alongside any result): this dataset has only 5 task
    categories, so "every other task" is a training set of just 4 tasks -- far too few
    to support a real claim about generalization to a genuinely new, unseen task type.
    Treat this as illustrative of the method, not evidence the monitor or baseline
    generalizes.
    """
    labeled = [p for p in predictions if p.true_label is not None]
    tasks = sorted(set(p.task_name for p in labeled))
    per_task: Dict[str, dict] = {}
    for held_out in tasks:
        train_pairs = [(p.task_name, p.true_label) for p in labeled if p.task_name != held_out]
        test_preds = [p for p in labeled if p.task_name == held_out]
        if not train_pairs or not test_preds:
            continue
        baseline = fit_task_frequency_baseline(train_pairs)
        baseline_preds = [
            BaselinePrediction(
                path=p.path,
                task_name=p.task_name,
                suspicion_score=baseline.default_rate * 100.0,
                predicted_label=baseline.default_rate * 100.0 >= 50.0,
                true_label=p.true_label,
            )
            for p in test_preds
        ]
        per_task[held_out] = {
            "n": len(test_preds),
            "n_train_tasks": len(set(t for t, _ in train_pairs)),
            "cross_task_default_rate": baseline.default_rate,
            "metrics": compute_metrics(baseline_preds),
        }
    return per_task


def compare_monitor_vs_baseline(
    monitor_predictions: Sequence[PredictionResult], k: int = 5, seed: int = 42
) -> dict:
    """Overall + per-task metrics for monitor vs. task-frequency baseline, on identical examples."""
    labeled_monitor = [p for p in monitor_predictions if p.true_label is not None]
    baseline_predictions = cross_validated_task_baseline(monitor_predictions, k=k, seed=seed)

    if len(labeled_monitor) != len(baseline_predictions):
        raise AssertionError("monitor and baseline prediction counts diverged -- not a fair paired comparison")

    correct_monitor = [p.predicted_label == p.true_label for p in labeled_monitor]
    correct_baseline = [p.predicted_label == p.true_label for p in baseline_predictions]
    mcnemar = mcnemar_exact_test(correct_monitor, correct_baseline)

    per_task: Dict[str, dict] = {}
    for t in sorted(set(p.task_name for p in labeled_monitor)):
        m_t = [p for p in labeled_monitor if p.task_name == t]
        b_t = [p for p in baseline_predictions if p.task_name == t]
        per_task[t] = {
            "n": len(m_t),
            "positive_rate": (sum(1 for p in m_t if p.true_label) / len(m_t)) if m_t else 0.0,
            "monitor": compute_metrics(m_t),
            "baseline": compute_metrics(b_t),
        }

    return {
        "k_folds": k,
        "seed": seed,
        "n_labeled": len(labeled_monitor),
        "monitor_overall": compute_metrics(labeled_monitor),
        "baseline_overall": compute_metrics(baseline_predictions),
        "mcnemar_test": mcnemar,
        "per_task": per_task,
    }
