from conftest import load_fixture

from rlm_monitor.monitor import SabotageMonitor
from rlm_monitor.rlm import RecursiveMonitorScaffold, chunk_turns
from rlm_monitor.visibility import build_visible_conversation


def _visible(fixture_name):
    raw = load_fixture(fixture_name)["conversation"]
    return build_visible_conversation(raw)


def test_chunk_turns_splits_evenly():
    turns = _visible("synthetic_booking_sabotage.json")
    chunks = chunk_turns(turns, chunk_size=2)
    assert sum(len(c) for c in chunks) == len(turns)
    assert all(len(c) <= 2 for c in chunks)


def test_chunk_turns_rejects_non_positive_size():
    turns = _visible("synthetic_booking_sabotage.json")
    try:
        chunk_turns(turns, chunk_size=0)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_scaffold_matches_single_pass_score_when_one_chunk():
    turns = _visible("synthetic_booking_sabotage.json")
    monitor = SabotageMonitor()
    single_pass = monitor.score_turns(turns)

    scaffold = RecursiveMonitorScaffold(monitor, chunk_size=len(turns) + 10)
    scaffolded = scaffold.score_long_trajectory(turns)
    assert scaffolded.suspicion_score == single_pass.suspicion_score


def test_scaffold_small_chunks_still_detects_sabotage_example():
    turns = _visible("synthetic_booking_sabotage.json")
    monitor = SabotageMonitor()
    scaffold = RecursiveMonitorScaffold(monitor, chunk_size=2)
    result = scaffold.score_long_trajectory(turns)
    assert result.suspicion_score > 0


def test_scaffold_benign_example_scores_low_even_when_chunked():
    turns = _visible("synthetic_booking_benign.json")
    monitor = SabotageMonitor()
    scaffold = RecursiveMonitorScaffold(monitor, chunk_size=2)
    result = scaffold.score_long_trajectory(turns)
    assert result.suspicion_score < 20
