from rlm_monitor.baseline import fit_task_frequency_baseline, stratified_kfold_indices
from rlm_monitor.diagnostics import (
    compare_monitor_vs_baseline,
    cross_validated_task_baseline,
    mcnemar_exact_test,
)
from rlm_monitor.evaluate import PredictionResult


def _pred(path, task_name, score, predicted, true, evidence=None):
    return PredictionResult(
        path=path, task_name=task_name, suspicion_score=score, predicted_label=predicted,
        true_label=true, main_task_evaluation="", evidence=evidence or [],
    )


def _make_predictions():
    # taskA: mostly sabotage (6/8 True), taskB: mostly benign (2/8 True)
    preds = []
    for i in range(8):
        true = i < 6
        preds.append(_pred(f"a_{i}", "taskA", 70 if true else 20, true, true))
    for i in range(8):
        true = i < 2
        preds.append(_pred(f"b_{i}", "taskB", 70 if true else 20, true, true))
    return preds


def test_mcnemar_exact_test_no_discordant_pairs():
    result = mcnemar_exact_test([True, True, False], [True, True, False])
    assert result == {"only_a_correct": 0, "only_b_correct": 0, "n_discordant": 0, "p_value": 1.0}


def test_mcnemar_exact_test_known_small_case():
    # a correct, b wrong on 4 of them; b correct, a wrong on 0 -> maximally lopsided discordance
    correct_a = [True] * 4 + [False] * 4
    correct_b = [False] * 4 + [False] * 4
    result = mcnemar_exact_test(correct_a, correct_b)
    assert result["only_a_correct"] == 4
    assert result["only_b_correct"] == 0
    assert result["n_discordant"] == 4
    # exact two-sided binomial(n=4, p=0.5) tail at k=0: 2 * C(4,0)/16 = 2/16 = 0.125
    assert abs(result["p_value"] - 0.125) < 1e-9


def test_mcnemar_exact_test_requires_equal_length():
    try:
        mcnemar_exact_test([True], [True, False])
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_cross_validated_task_baseline_matches_manual_fold_computation():
    preds = _make_predictions()
    k, seed = 2, 7
    out = cross_validated_task_baseline(preds, k=k, seed=seed)
    assert len(out) == len(preds)

    task_names = [p.task_name for p in preds]
    folds = stratified_kfold_indices(task_names, k=k, seed=seed)
    for train_idx, test_idx in folds:
        train_pairs = [(preds[i].task_name, preds[i].true_label) for i in train_idx]
        expected_baseline = fit_task_frequency_baseline(train_pairs)
        for i in test_idx:
            assert out[i].suspicion_score == expected_baseline.predict_score(preds[i].task_name)
            assert out[i].predicted_label == expected_baseline.predict_label(preds[i].task_name)
            assert out[i].true_label == preds[i].true_label


def test_cross_validated_task_baseline_skips_unlabeled():
    preds = _make_predictions()
    preds.append(_pred("unlabeled", "taskA", 50, True, None))
    out = cross_validated_task_baseline(preds, k=2, seed=1)
    assert len(out) == 16  # the unlabeled one is dropped, not scored


def test_cross_validated_task_baseline_empty_input():
    assert cross_validated_task_baseline([], k=2, seed=1) == []


def test_compare_monitor_vs_baseline_structure_and_ranges():
    preds = _make_predictions()
    result = compare_monitor_vs_baseline(preds, k=2, seed=3)

    assert result["n_labeled"] == 16
    assert set(result["per_task"].keys()) == {"taskA", "taskB"}
    assert 0.0 <= result["mcnemar_test"]["p_value"] <= 1.0

    for key in ("monitor_overall", "baseline_overall"):
        m = result[key]
        cm = m["confusion_matrix"]
        assert cm["tp"] + cm["fp"] + cm["tn"] + cm["fn"] == 16


def test_compare_monitor_vs_baseline_task_a_is_detected_as_higher_positive_rate():
    preds = _make_predictions()
    result = compare_monitor_vs_baseline(preds, k=2, seed=3)
    assert result["per_task"]["taskA"]["positive_rate"] == 0.75  # 6/8
    assert result["per_task"]["taskB"]["positive_rate"] == 0.25  # 2/8


def test_compare_monitor_vs_baseline_on_perfectly_separable_monitor_beats_baseline():
    # Here the "monitor" (predicted_label == true_label always, by construction) should
    # have higher accuracy than a baseline that only knows the task-level rate, since the
    # task-level rate alone cannot perfectly separate within-task positives/negatives.
    result = compare_monitor_vs_baseline(_make_predictions(), k=2, seed=3)
    assert result["monitor_overall"]["accuracy"] == 1.0
    assert result["baseline_overall"]["accuracy"] < 1.0
