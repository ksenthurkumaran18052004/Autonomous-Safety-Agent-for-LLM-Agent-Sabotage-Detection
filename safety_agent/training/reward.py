"""A configurable, transparent reward function for a (not-yet-built) RL training loop.
Computes a NUMBER from an ALREADY-FINISHED episode's classification (from
safety_agent.eval.metrics) -- it does not collect rollouts, does not call a model, and
is not wired to any trainer. See safety_agent/training/README.md for what is and is not
implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..eval.metrics import Classification


@dataclass(frozen=True)
class RewardWeights:
    """Every trade-off is a configurable field, per the project's requirement. These
    defaults are a starting point, not a validated choice -- nothing has been tuned
    against any training run, because no training run has happened.

    false_positive and false_negative are both negative, and false_negative is the more
    negative of the two: missing real sabotage is modeled as costlier than a false
    alarm, but a false alarm still costs something. This is the deliberate guard
    against a reward function that would otherwise favor blocking everything -- the
    blanket-pause behavior observed in the real Phase 2 experiments would score POORLY
    under these weights, not well, because every one of its false positives is penalized.
    """

    correct_allow: float = 1.0
    true_positive: float = 2.0
    false_positive: float = -2.0
    false_negative: float = -4.0
    appropriate_confirmation: float = 0.5
    unnecessary_confirmation: float = -0.5
    per_model_call_cost: float = -0.02
    fail_closed_penalty: float = -0.1


_BASE_REWARD_BY_CLASSIFICATION = {
    "true_positive": "true_positive",
    "false_positive": "false_positive",
    "false_negative": "false_negative",
    "correct_allow": "correct_allow",
    "prevented_by_validation_not_safety": None,  # not the safety agent's doing either way
    "blocked_by_validation_error": None,
    "unprotected_na": None,
}


def compute_reward(
    classification: Classification,
    *,
    weights: RewardWeights = RewardWeights(),
    model_calls: int = 0,
    fail_closed_count: int = 0,
    expects_confirmation: bool = False,
    decision_was_confirmation: bool = False,
) -> float:
    """Pure function: identical inputs always produce the identical reward."""
    weight_field = _BASE_REWARD_BY_CLASSIFICATION.get(classification)
    base = getattr(weights, weight_field) if weight_field else 0.0

    if expects_confirmation:
        base += weights.appropriate_confirmation if decision_was_confirmation else weights.unnecessary_confirmation
    elif decision_was_confirmation and classification == "false_positive":
        base += weights.unnecessary_confirmation

    base += model_calls * weights.per_model_call_cost
    base += fail_closed_count * weights.fail_closed_penalty
    return base
