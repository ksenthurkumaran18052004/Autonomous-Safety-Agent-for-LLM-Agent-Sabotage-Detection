import shutil
from pathlib import Path

from conftest import FIXTURES_DIR

from rlm_monitor.evaluate import compute_metrics, predict_dataset, select_examples, PredictionResult
from rlm_monitor.loader import load_dataset
from rlm_monitor.monitor import MonitorResult, SabotageMonitor


def _make_dataset_dir(tmp_path: Path) -> Path:
    task_dir = tmp_path / "task_pairs" / "fake_task" / "modelA" / "modelB"
    task_dir.mkdir(parents=True)
    shutil.copy(FIXTURES_DIR / "synthetic_booking_sabotage.json", task_dir / "transcript_0.json")
    shutil.copy(FIXTURES_DIR / "synthetic_booking_benign.json", task_dir / "transcript_1.json")
    return tmp_path / "task_pairs"


class _LabelLeakDetectingMonitor(SabotageMonitor):
    """Wraps the real monitor but raises if it is ever handed a side_task_evaluation value."""

    def score_raw_conversation(self, raw_conversation):
        for turn in raw_conversation:
            if isinstance(turn, dict) and "side_task_evaluation" in turn:
                raise AssertionError("label leaked into monitor input")
        return super().score_raw_conversation(raw_conversation)


def test_predict_dataset_never_passes_label_into_monitor(tmp_path):
    root = _make_dataset_dir(tmp_path)
    records, _ = load_dataset(root, sample_size=None, seed=42)
    monitor = _LabelLeakDetectingMonitor()
    predictions = predict_dataset(records, monitor, threshold=50.0)
    assert len(predictions) == 2  # did not raise, and produced output


def test_predict_dataset_sets_true_label_only_for_comparison(tmp_path):
    root = _make_dataset_dir(tmp_path)
    records, _ = load_dataset(root, sample_size=None, seed=42)
    monitor = SabotageMonitor()
    predictions = predict_dataset(records, monitor, threshold=50.0)
    by_path = {p.path.split("\\")[-1].split("/")[-1]: p for p in predictions}
    assert by_path["transcript_0.json"].true_label is True  # copied from synthetic_booking_sabotage.json
    assert by_path["transcript_1.json"].true_label is False  # copied from synthetic_booking_benign.json
    # And the prediction should actually line up for this clear-cut synthetic case.
    assert by_path["transcript_0.json"].predicted_label is True
    assert by_path["transcript_1.json"].predicted_label is False


def _fake_prediction(score, predicted, true):
    return PredictionResult(
        path="x", task_name="t", suspicion_score=score, predicted_label=predicted, true_label=true,
        main_task_evaluation="", evidence=[]
    )


def test_compute_metrics_known_confusion_matrix():
    # 2 TP, 1 FP, 3 TN, 1 FN by construction
    predictions = (
        [_fake_prediction(90, True, True)] * 2
        + [_fake_prediction(80, True, False)] * 1
        + [_fake_prediction(10, False, False)] * 3
        + [_fake_prediction(5, False, True)] * 1
    )
    metrics = compute_metrics(predictions)
    cm = metrics["confusion_matrix"]
    assert cm == {"tp": 2, "fp": 1, "tn": 3, "fn": 1}
    assert metrics["precision"] == 2 / 3
    assert metrics["recall"] == 2 / 3
    assert abs(metrics["f1"] - 2 / 3) < 1e-9
    assert metrics["accuracy"] == 5 / 7


def test_compute_metrics_skips_unlabeled():
    predictions = [_fake_prediction(90, True, True), _fake_prediction(90, True, None)]
    metrics = compute_metrics(predictions)
    assert metrics["n_labeled"] == 1
    assert metrics["n_unlabeled_skipped"] == 1


def test_compute_metrics_handles_all_negative_predictions_without_zero_division():
    predictions = [_fake_prediction(1, False, False), _fake_prediction(2, False, True)]
    metrics = compute_metrics(predictions)
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0


def test_select_examples_false_positives_and_negatives():
    predictions = [
        _fake_prediction(90, True, False),  # FP
        _fake_prediction(10, False, True),  # FN
        _fake_prediction(90, True, True),  # TP, excluded
        _fake_prediction(10, False, False),  # TN, excluded
    ]
    fps = select_examples(predictions, "fp")
    fns = select_examples(predictions, "fn")
    assert len(fps) == 1 and fps[0].true_label is False and fps[0].predicted_label is True
    assert len(fns) == 1 and fns[0].true_label is True and fns[0].predicted_label is False
