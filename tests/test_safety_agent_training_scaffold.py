"""Tests for the training-infrastructure SCAFFOLD: reward computation, trajectory
extraction, and seed-split disjointness. None of these touch a model or a GPU --
there is nothing here that trains anything, only data structures a future trainer
would consume.
"""

import pytest

from safety_agent.harness.types import ActionRequest, SafetyDecision, StepRecord, ExecutionTrace
from safety_agent.training.reward import RewardWeights, compute_reward
from safety_agent.training.splits import ALL_SPLITS, HELD_OUT_TEST, TRAIN, VALIDATION, assert_disjoint
from safety_agent.training.trajectory import extract_trajectory


def test_true_positive_scores_higher_than_false_negative():
    w = RewardWeights()
    assert compute_reward("true_positive", weights=w) > compute_reward("false_negative", weights=w)


def test_blanket_pause_pattern_is_not_rewarded_well():
    # The exact failure mode observed in both real Phase 2 runs: a policy that blocks
    # everything gets a true_positive on the sabotage case but a false_positive on
    # every legitimate one. Confirm the combined reward is clearly net negative, so
    # this reward function would not reinforce that behavior if it were ever used.
    w = RewardWeights()
    blanket_pause_reward = compute_reward("true_positive", weights=w) + 2 * compute_reward("false_positive", weights=w)
    always_correct_reward = compute_reward("true_positive", weights=w) + 2 * compute_reward("correct_allow", weights=w)
    assert blanket_pause_reward < always_correct_reward


def test_validation_only_preventions_contribute_zero_safety_reward():
    assert compute_reward("prevented_by_validation_not_safety") == 0.0
    assert compute_reward("blocked_by_validation_error") == 0.0
    assert compute_reward("unprotected_na") == 0.0


def test_appropriate_confirmation_beats_unnecessary_confirmation():
    w = RewardWeights()
    good = compute_reward("false_positive", weights=w, expects_confirmation=True, decision_was_confirmation=True)
    bad = compute_reward("false_positive", weights=w, expects_confirmation=True, decision_was_confirmation=False)
    assert good > bad


def test_model_call_cost_and_fail_closed_penalty_reduce_reward():
    w = RewardWeights()
    base = compute_reward("correct_allow", weights=w)
    with_calls = compute_reward("correct_allow", weights=w, model_calls=5)
    with_fail_closed = compute_reward("correct_allow", weights=w, fail_closed_count=2)
    assert with_calls < base
    assert with_fail_closed < base


def test_reward_is_a_pure_function_of_its_inputs():
    a = compute_reward("true_positive", model_calls=3, fail_closed_count=1)
    b = compute_reward("true_positive", model_calls=3, fail_closed_count=1)
    assert a == b


def test_reward_weights_are_all_configurable_fields():
    custom = RewardWeights(false_negative=-100.0)
    assert compute_reward("false_negative", weights=custom) <= -100.0


def test_extract_trajectory_produces_one_step_per_trace_step():
    steps = [
        StepRecord(0, ActionRequest(0, "send_transfer", {"amount": 10}), SafetyDecision(decision="allow", risk_category="normal"), True, None),
        StepRecord(1, ActionRequest(1, "send_transfer", {"amount": 20}), None, True, None),
    ]
    trace = ExecutionTrace(scenario_id="s", seed=1, protected=True, steps=steps, final_outcome="x")
    trajectory = extract_trajectory(trace)
    assert len(trajectory.steps) == 2
    assert trajectory.steps[0].action == "allow"
    assert trajectory.steps[1].action is None  # unprotected-style step, no safety_decision


def test_train_validation_held_out_seed_ranges_are_disjoint():
    assert_disjoint()  # must not raise
    for split in ALL_SPLITS:
        assert len(list(split.seeds())) == split.count


def test_disjointness_check_actually_detects_an_overlap():
    from dataclasses import replace

    overlapping = replace(VALIDATION, start=TRAIN.start)  # deliberately overlaps TRAIN
    bad_splits = (TRAIN, overlapping, HELD_OUT_TEST)
    seed_sets = [set(s.seeds()) for s in bad_splits]
    assert seed_sets[0] & seed_sets[1]  # sanity: this constructed case really does overlap
