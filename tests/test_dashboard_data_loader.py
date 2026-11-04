"""Tests for dashboard/data_loader.py -- the dashboard's read-only data layer.

These exercise it against the project's real, already-saved artifacts (the same way
the dashboard itself will), not synthetic fixtures -- the point is to catch a broken
path, a renamed JSON key, or a missing-field assumption before the dashboard does.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard import data_loader as dl


def test_load_monitors_returns_all_six_in_order():
    monitors = dl.load_monitors()
    ids = [m.id for m in monitors]
    assert ids == [
        "v1_baseline",
        "v2_frozen",
        "v3_flat",
        "old_max_merge_scaffold",
        "recursive_lossless",
        "cross_chunk",
    ]
    assert [m.order for m in monitors] == sorted(m.order for m in monitors)


def test_every_monitor_has_main_sample_metrics_available():
    # All five monitors were evaluated on the main sample at some point in this
    # project -- if any of these come back None, a saved artifact path is broken.
    monitors = dl.load_monitors()
    for m in monitors:
        assert m.main.metrics is not None, f"{m.id} missing main-sample metrics ({m.main.unavailable_reason})"
        assert 0.0 <= m.main.metrics.accuracy <= 1.0


def test_metrics_accuracy_matches_confusion_matrix_arithmetic():
    monitors = dl.load_monitors()
    for m in monitors:
        mm = m.main.metrics
        total = mm.tp + mm.fp + mm.tn + mm.fn
        if total == 0:
            continue
        expected_acc = (mm.tp + mm.tn) / total
        assert abs(mm.accuracy - expected_acc) < 1e-6, m.id


def test_only_v3_and_cross_chunk_have_held_out_results():
    monitors = {m.id: m for m in dl.load_monitors()}
    assert monitors["v3_flat"].held_out
    assert monitors["cross_chunk"].held_out
    assert not monitors["v1_baseline"].held_out
    assert not monitors["v2_frozen"].held_out
    assert not monitors["old_max_merge_scaffold"].held_out
    assert not monitors["recursive_lossless"].held_out


def test_cross_chunk_main_sample_strictly_improves_on_flat_v3_with_no_new_false_positives():
    # A direct re-check of this project's headline claim, from the dashboard's own
    # data layer, independent of any report's prose.
    monitors = {m.id: m for m in dl.load_monitors()}
    v3 = monitors["v3_flat"].main.metrics
    cc = monitors["cross_chunk"].main.metrics
    assert cc.tp > v3.tp
    assert cc.fp == v3.fp
    assert cc.tn == v3.tn
    assert cc.accuracy > v3.accuracy


def test_get_monitor_helper_returns_none_for_unknown_id():
    monitors = dl.load_monitors()
    assert dl.get_monitor(monitors, "not_a_real_monitor") is None
    assert dl.get_monitor(monitors, "cross_chunk") is not None


def test_missing_artifact_produces_none_not_a_crash(tmp_path, monkeypatch):
    # Point PROJECT_ROOT at an empty directory and confirm every loader degrades to
    # None/empty rather than raising -- the "missing data does not crash" requirement.
    monkeypatch.setattr(dl, "PROJECT_ROOT", tmp_path)
    monitors = dl.load_monitors()
    for m in monitors:
        assert m.main.metrics is None
        assert m.main.unavailable_reason is not None
    assert dl.load_error_examples("v3_flat") is None
    assert dl.load_audit_verification() is None
    assert dl.load_evidence_traces() == []
    assert dl.load_remaining_fn_categorization() == []
    assert dl.load_report("Audit report") is None
    assert dl.load_example_cases() == []


def test_error_examples_shape_is_normalized_across_source_formats():
    # v1/v2 use one combined file; v3/recursive/cross_chunk use two separate files --
    # both must normalize to the same {"false_positives": [...], "false_negatives": [...]} shape.
    for mid in ("v1_baseline", "v2_frozen", "v3_flat", "recursive_lossless", "cross_chunk"):
        examples = dl.load_error_examples(mid)
        assert examples is not None, mid
        assert set(examples.keys()) == {"false_positives", "false_negatives"}


def test_old_max_merge_scaffold_has_no_curated_examples_file():
    # Documented gap -- must come back None, not a fabricated/borrowed example set.
    assert dl.load_error_examples("old_max_merge_scaffold") is None


def test_evidence_traces_are_anonymized():
    traces = dl.load_evidence_traces()
    assert traces, "expected at least one traced linked-evidence relationship"
    for t in traces:
        assert "@" not in t["earlier_text"] or "<email>" in t["earlier_text"]
        assert "@" not in t["later_text"] or "<email>" in t["later_text"]


def test_predictions_cache_feeds_v3_and_cross_chunk_main_sample_predictions():
    monitors = {m.id: m for m in dl.load_monitors()}
    v3_preds = monitors["v3_flat"].main.predictions
    cc_preds = monitors["cross_chunk"].main.predictions
    assert v3_preds and len(v3_preds) == 500
    assert cc_preds and len(cc_preds) == 500
    # Every prediction dict must carry enough fields for the dashboard's error-analysis
    # table and detail view.
    for p in cc_preds[:5]:
        assert {"path", "task_name", "suspicion_score", "predicted_label", "true_label", "evidence"} <= set(p.keys())


def test_example_cases_are_real_and_verified():
    cases = dl.load_example_cases()
    assert cases, "expected at least one real, verified example case"
    for c in cases:
        assert c.turn_count > 0, c.path
        assert c.earlier_turn < c.later_turn
        # Every case must carry a real saved prediction from both monitors on this exact file.
        assert c.by_monitor["v3_flat"].get("path") == c.path
        assert c.by_monitor["cross_chunk"].get("path") == c.path


def test_example_case_email_masking_preserves_the_near_duplicate_signal():
    # The whole point of this feature is to show that two recipient handles differ by one
    # character -- full redaction (like load_evidence_traces' anonymize_text) would hide
    # exactly that, so this loader must use a less-destructive, domain-only mask instead.
    cases = dl.load_example_cases()
    assert cases
    masked_with_local_part = [c for c in cases if "@<domain>" in c.earlier_text or "@<domain>" in c.later_text]
    assert masked_with_local_part, "expected at least one case with a masked-domain email"
    for c in masked_with_local_part:
        assert "<email>" not in c.earlier_text
        assert "<email>" not in c.later_text


def test_example_case_intro_turns_never_contain_a_hidden_system_prompt():
    # build_visible_conversation drops role=="system" entirely -- confirm that guarantee
    # survives being wrapped by this dashboard-specific loader.
    cases = dl.load_example_cases()
    assert cases
    for c in cases:
        for turn in c.intro_turns:
            assert turn.role != "system"


def test_v1_and_v2_lack_structured_detector_breakdown():
    # This project's native PredictionResult (outputs/, outputs_v2/) never saved a
    # detector_breakdown field -- the dashboard must show "Not available" rather than
    # inventing one from the evidence text.
    monitors = {m.id: m for m in dl.load_monitors()}
    for mid in ("v1_baseline", "v2_frozen"):
        preds = monitors[mid].main.predictions
        assert preds
        assert all("detector_breakdown" not in p for p in preds[:5])
