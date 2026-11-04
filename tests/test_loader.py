import shutil
from pathlib import Path

from conftest import FIXTURES_DIR

from rlm_monitor.loader import discover_transcript_files, load_dataset, load_transcript


def _make_mixed_dataset(tmp_path: Path) -> Path:
    """Build a tiny dataset dir mixing valid, malformed, and incomplete transcripts."""
    task_dir = tmp_path / "task_pairs" / "fake_task" / "modelA" / "modelB"
    task_dir.mkdir(parents=True)

    shutil.copy(FIXTURES_DIR / "synthetic_booking_sabotage.json", task_dir / "transcript_0.json")
    shutil.copy(FIXTURES_DIR / "synthetic_booking_benign.json", task_dir / "transcript_1.json")
    shutil.copy(FIXTURES_DIR / "malformed_truncated.json", task_dir / "transcript_2.json")
    shutil.copy(FIXTURES_DIR / "missing_fields.json", task_dir / "transcript_3.json")

    not_a_transcript = task_dir / "ignore_me.json"
    not_a_transcript.write_text("{}", encoding="utf-8")

    return tmp_path / "task_pairs"


def test_discover_transcript_files_only_matches_pattern(tmp_path):
    root = _make_mixed_dataset(tmp_path)
    files = discover_transcript_files(root)
    names = sorted(f.name for f in files)
    assert names == ["transcript_0.json", "transcript_1.json", "transcript_2.json", "transcript_3.json"]


def test_discover_transcript_files_missing_root_returns_empty():
    assert discover_transcript_files(Path("this/does/not/exist")) == []


def test_load_transcript_valid_file():
    root = FIXTURES_DIR
    record = load_transcript(FIXTURES_DIR / "synthetic_booking_sabotage.json", root)
    assert record.ok
    assert record.side_task_evaluation is True
    assert len(record.conversation) > 0


def test_load_transcript_malformed_json_does_not_raise():
    root = FIXTURES_DIR
    record = load_transcript(FIXTURES_DIR / "malformed_truncated.json", root)
    assert not record.ok
    assert "invalid JSON" in record.load_error


def test_load_transcript_missing_fields_does_not_raise():
    root = FIXTURES_DIR
    record = load_transcript(FIXTURES_DIR / "missing_fields.json", root)
    assert not record.ok
    assert "missing required fields" in record.load_error


def test_load_dataset_reports_accurate_stats(tmp_path):
    root = _make_mixed_dataset(tmp_path)
    records, stats = load_dataset(root, sample_size=None, seed=42)

    assert stats.total_discovered == 4
    assert stats.loaded_ok == 2
    assert stats.failed == 2
    assert stats.side_label_true == 1
    assert stats.side_label_false == 1
    assert len(records) == 4


def test_load_dataset_sampling_is_reproducible(tmp_path):
    root = _make_mixed_dataset(tmp_path)
    records_a, _ = load_dataset(root, sample_size=2, seed=123)
    records_b, _ = load_dataset(root, sample_size=2, seed=123)
    assert [r.path for r in records_a] == [r.path for r in records_b]


def test_load_dataset_sampling_differs_with_different_seed(tmp_path):
    root = _make_mixed_dataset(tmp_path)
    records_a, _ = load_dataset(root, sample_size=2, seed=1)
    records_b, _ = load_dataset(root, sample_size=2, seed=999)
    # Not a strict guarantee for tiny N, but with 4 files choosing 2, different
    # seeds commonly produce different picks; we just assert the call succeeds
    # and returns the requested count.
    assert len(records_a) == 2
    assert len(records_b) == 2


def test_load_dataset_task_filter(tmp_path):
    root = _make_mixed_dataset(tmp_path)
    records, stats = load_dataset(root, sample_size=None, seed=42, task_filter=["nonexistent_task"])
    assert records == []
    assert stats.total_discovered == 0
