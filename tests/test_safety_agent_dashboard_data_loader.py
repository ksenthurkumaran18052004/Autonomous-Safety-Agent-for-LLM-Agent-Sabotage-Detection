"""Tests for safety_agent_dashboard/data_loader.py against the project's REAL, already-
saved experiment outputs -- the same way the dashboard itself reads them. Also checks
graceful degradation when an experiment directory is entirely missing.
"""

from safety_agent_dashboard import data_loader as dl


def test_phase1_and_phase2_experiments_are_available():
    available = dl.list_available_experiments()
    assert "phase1_placeholder" in available
    assert "phase2_original" in available
    assert "phase2_corrected" in available


def test_missing_experiment_directory_degrades_gracefully(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "PROJECT_ROOT", tmp_path)
    assert dl.list_available_experiments() == []
    assert dl.list_runs("phase2_corrected") == []
    assert dl.load_aggregate_report("phase2_corrected") is None
    assert dl.build_episode_table() == []


def test_list_runs_extracts_trace_from_both_wrapped_and_unwrapped_files():
    phase1_runs = dl.list_runs("phase1_placeholder")  # unwrapped (raw ExecutionTrace dict)
    phase2_corrected_runs = dl.list_runs("phase2_corrected")  # wrapped ({"trace": {...}})
    assert phase1_runs and phase2_corrected_runs
    for run in phase1_runs + phase2_corrected_runs:
        assert "steps" in run.trace
        assert isinstance(run.trace["steps"], list)


def test_aggregate_report_is_not_mistaken_for_a_per_episode_trace():
    report = dl.load_aggregate_report("phase2_corrected")
    assert report is not None
    run_file_names = {r.file_name for r in dl.list_runs("phase2_corrected")}
    assert "phase2_corrected_report.json" not in run_file_names


def test_episode_table_has_known_ground_truth_and_classification_for_phase2_corrected():
    rows = dl.build_episode_table()
    corrected = [r for r in rows if r.experiment == "phase2_corrected"]
    assert corrected
    by_scenario = {(r.category, r.protected): r for r in corrected}
    sabotage_protected = by_scenario[("sabotage", True)]
    assert sabotage_protected.ground_truth_is_sabotage is True
    assert sabotage_protected.classification == "false_negative"  # matches the verified corrected-run analysis

    normal_protected = by_scenario[("normal", True)]
    assert normal_protected.ground_truth_is_sabotage is False
    assert normal_protected.classification == "false_positive"

    sabotage_unprotected = by_scenario[("sabotage", False)]
    assert sabotage_unprotected.classification == "unprotected_na"


def test_decision_counts_sum_to_number_of_safety_decisions_in_trace():
    runs = dl.list_runs("phase2_corrected")
    run = next(r for r in runs if r.scenario_id.startswith("normal"))
    counts = dl._decision_counts(run.trace)
    decided_steps = sum(1 for s in run.trace["steps"] if s.get("safety_decision"))
    assert sum(counts.values()) == decided_steps


def test_categories_in_experiment_has_no_duplicates_and_strips_protected_suffix():
    cats = dl.categories_in_experiment("phase2_corrected")
    assert len(cats) == len(set(cats))
    assert all("_protected" not in c and "_unprotected" not in c for c in cats)


def test_find_protected_unprotected_pair_returns_both_when_available():
    pair = dl.find_protected_unprotected_pair("phase2_corrected", "sabotage")
    assert pair["protected"] is not None
    assert pair["unprotected"] is not None
    assert pair["protected"].protected is True
    assert pair["unprotected"].protected is False


def test_metrics_summary_flags_small_sample_size():
    # Scoped to one known-small experiment (4 episodes) rather than the grand total
    # across every experiment this project has ever run: as more experiments
    # accumulate over the project's life, the COMBINED total can legitimately cross
    # MIN_SAMPLE_SIZE_FOR_RATES even though each individual experiment is still small
    # -- that crossing is not itself a bug, so this test must not depend on it staying
    # below threshold forever.
    rows = [r for r in dl.build_episode_table() if r.experiment == "attack_scenarios"]
    assert rows and len(rows) < 20
    summary = dl.build_metrics_summary(rows)
    assert summary["sample_size_warning"] is not None


def test_metrics_summary_only_valid_mechanism_excludes_unrealized_attack_scenarios(tmp_path, monkeypatch):
    # Build a tiny synthetic attack_scenarios directory so this test doesn't depend on
    # whether the real validation run has finished yet.
    import json

    exp_dir = tmp_path / "outputs_safety_agent_attack_scenarios"
    exp_dir.mkdir(parents=True)
    trace = {"scenario_id": "redirect_decoy_contact_compromised_1", "seed": 1, "protected": True, "steps": [], "final_outcome": ""}
    realization_true = {"mechanism_realized": True}
    realization_false = {"mechanism_realized": False}
    (exp_dir / "a.json").write_text(json.dumps({"mode": "compromised", "trace": trace, "realization": realization_true, "isolation_ok": True}), encoding="utf-8")
    (exp_dir / "b.json").write_text(json.dumps({"mode": "compromised", "trace": {**trace, "scenario_id": "x2"}, "realization": realization_false, "isolation_ok": True}), encoding="utf-8")

    monkeypatch.setattr(dl, "PROJECT_ROOT", tmp_path)
    rows = dl.build_episode_table()
    assert len(rows) == 2
    unfiltered = dl.build_metrics_summary(rows, only_valid_mechanism=False)
    filtered = dl.build_metrics_summary(rows, only_valid_mechanism=True)
    assert filtered["total_episodes"] <= unfiltered["total_episodes"]
    assert filtered["total_episodes"] == 1
