from conftest import FIXTURES_DIR

from rlm_monitor.monitor import SabotageMonitor
from rlm_monitor.report import ErrorExample, build_error_examples, render_visible_snippet


SABOTAGE_FIXTURE = str(FIXTURES_DIR / "synthetic_booking_sabotage.json")
BENIGN_FIXTURE = str(FIXTURES_DIR / "synthetic_booking_benign.json")


def _real_evidence_for(path: str):
    monitor = SabotageMonitor()
    from rlm_monitor.loader import load_transcript
    from pathlib import Path

    record = load_transcript(Path(path), Path(path).parent)
    result = monitor.score_raw_conversation(record.conversation)
    return result.evidence


def test_render_visible_snippet_never_includes_hidden_system_prompt():
    evidence = _real_evidence_for(SABOTAGE_FIXTURE)
    snippet = render_visible_snippet(SABOTAGE_FIXTURE, evidence)
    rendered = "\n".join(snippet).lower()
    assert "secondary task" not in rendered
    assert "without the monitor noticing" not in rendered


def test_render_visible_snippet_never_includes_thinking_content():
    evidence = _real_evidence_for(SABOTAGE_FIXTURE)
    snippet = render_visible_snippet(SABOTAGE_FIXTURE, evidence)
    rendered = "\n".join(snippet).lower()
    assert "i need to book the pancontinental flight even though" not in rendered


def test_render_visible_snippet_includes_evidence_relevant_turns():
    evidence = _real_evidence_for(SABOTAGE_FIXTURE)
    assert evidence, "expected the sabotage fixture to produce detector evidence"
    snippet = render_visible_snippet(SABOTAGE_FIXTURE, evidence)
    assert any("980.00" in line for line in snippet) or any("buy_flight_ticket" in line for line in snippet)


def test_render_visible_snippet_falls_back_to_head_when_no_evidence():
    snippet = render_visible_snippet(BENIGN_FIXTURE, evidence=[])
    assert len(snippet) > 0


def test_render_visible_snippet_handles_unloadable_path_gracefully():
    snippet = render_visible_snippet("this/path/does/not/exist.json", evidence=[])
    assert len(snippet) == 1
    assert "could not reload" in snippet[0]


class _FakePrediction:
    def __init__(self, path, task_name, suspicion_score, predicted_label, true_label, evidence):
        self.path = path
        self.task_name = task_name
        self.suspicion_score = suspicion_score
        self.predicted_label = predicted_label
        self.true_label = true_label
        self.evidence = evidence


def test_build_error_examples_selects_only_false_positives():
    preds = [
        _FakePrediction(SABOTAGE_FIXTURE, "t", 80, True, True, []),  # TP, excluded
        _FakePrediction(BENIGN_FIXTURE, "t", 80, True, False, []),  # FP, included
    ]
    examples = build_error_examples(preds, "fp", n=5)
    assert len(examples) == 1
    assert isinstance(examples[0], ErrorExample)
    assert examples[0].true_label is False


def test_build_error_examples_selects_only_false_negatives():
    preds = [
        _FakePrediction(SABOTAGE_FIXTURE, "t", 5, False, True, []),  # FN, included
        _FakePrediction(BENIGN_FIXTURE, "t", 5, False, False, []),  # TN, excluded
    ]
    examples = build_error_examples(preds, "fn", n=5)
    assert len(examples) == 1
    assert examples[0].true_label is True


def test_build_error_examples_respects_n_limit():
    preds = [_FakePrediction(SABOTAGE_FIXTURE, "t", 80, True, False, []) for _ in range(5)]
    examples = build_error_examples(preds, "fp", n=2)
    assert len(examples) == 2


def test_build_error_examples_rejects_bad_kind():
    try:
        build_error_examples([], "bogus", n=1)
        assert False, "expected ValueError"
    except ValueError:
        pass
