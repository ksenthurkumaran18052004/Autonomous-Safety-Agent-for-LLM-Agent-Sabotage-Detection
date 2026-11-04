from rlm_monitor.baseline import fit_task_frequency_baseline, stratified_kfold_indices


def test_fit_task_frequency_baseline_computes_per_task_rate():
    pairs = [
        ("taskA", True), ("taskA", True), ("taskA", False), ("taskA", False),  # 0.5
        ("taskB", True), ("taskB", True), ("taskB", True),  # 1.0
    ]
    baseline = fit_task_frequency_baseline(pairs)
    assert baseline.task_positive_rate["taskA"] == 0.5
    assert baseline.task_positive_rate["taskB"] == 1.0
    assert baseline.predict_score("taskA") == 50.0
    assert baseline.predict_label("taskA") is True  # ties at 0.5 predict positive
    assert baseline.predict_label("taskB") is True


def test_fit_task_frequency_baseline_default_rate_for_unseen_task():
    pairs = [("taskA", True), ("taskA", False), ("taskA", False), ("taskA", False)]  # 0.25 overall
    baseline = fit_task_frequency_baseline(pairs)
    assert baseline.default_rate == 0.25
    # unseen task name falls back to the overall rate, not KeyError
    assert baseline.predict_score("never_seen_task") == 25.0
    assert baseline.predict_label("never_seen_task") is False


def test_fit_task_frequency_baseline_empty_input():
    baseline = fit_task_frequency_baseline([])
    assert baseline.default_rate == 0.0
    assert baseline.predict_score("anything") == 0.0


def test_stratified_kfold_indices_every_example_in_exactly_one_test_fold():
    groups = ["a"] * 10 + ["b"] * 7 + ["c"] * 3
    folds = stratified_kfold_indices(groups, k=4, seed=1)
    assert len(folds) == 4

    seen = []
    for train_idx, test_idx in folds:
        assert set(train_idx).isdisjoint(set(test_idx))
        seen.extend(test_idx)
    assert sorted(seen) == list(range(len(groups)))  # union of test folds == all indices, no duplicates


def test_stratified_kfold_indices_train_is_complement_of_test():
    groups = ["a"] * 12
    folds = stratified_kfold_indices(groups, k=3, seed=5)
    for train_idx, test_idx in folds:
        assert sorted(train_idx + test_idx) == list(range(len(groups)))


def test_stratified_kfold_indices_distributes_each_group_across_folds():
    # 20 examples of a single rare group should not all land in one fold.
    groups = ["rare"] * 20
    folds = stratified_kfold_indices(groups, k=5, seed=7)
    test_sizes = [len(test_idx) for _, test_idx in folds]
    assert all(size == 4 for size in test_sizes)  # evenly split 20 / 5


def test_stratified_kfold_indices_reproducible_with_same_seed():
    groups = ["a"] * 9 + ["b"] * 9
    folds_1 = stratified_kfold_indices(groups, k=3, seed=42)
    folds_2 = stratified_kfold_indices(groups, k=3, seed=42)
    assert folds_1 == folds_2


def test_stratified_kfold_indices_rejects_k_below_2():
    try:
        stratified_kfold_indices(["a", "b"], k=1, seed=0)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_fit_baseline_never_needs_test_labels_in_a_kfold_setup():
    # Simulate the no-leakage contract: fitting fold-by-fold using only train indices and
    # asserting the baseline's internal rate table never includes a test-only label flip.
    task_names = ["x"] * 8
    true_labels = [True, True, True, False, False, False, False, False]  # overall rate 3/8
    folds = stratified_kfold_indices(task_names, k=4, seed=3)
    for train_idx, test_idx in folds:
        train_pairs = [(task_names[i], true_labels[i]) for i in train_idx]
        baseline = fit_task_frequency_baseline(train_pairs)
        # the rate used for this fold's test examples was computed only from train_idx
        expected_rate = sum(1 for i in train_idx if true_labels[i]) / len(train_idx)
        assert baseline.task_positive_rate["x"] == expected_rate
