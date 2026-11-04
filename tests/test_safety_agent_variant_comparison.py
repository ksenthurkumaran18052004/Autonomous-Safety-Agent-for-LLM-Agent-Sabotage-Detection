"""Tests for eval/variant_comparison.py: the glue that runs the same scripted scenario
through all three safety-agent variants and counts model calls / investigation usage
consistently. MockLLM-backed only -- no real model.
"""

import json

from safety_agent.eval.variant_comparison import run_variant
from safety_agent.harness.environment import BankTransferEnvironment
from safety_agent.harness.scenarios import generate_scenario
from safety_agent.harness.task_agent import ScriptedTaskAgent
from safety_agent.harness.types import InvestigationBudget
from safety_agent.models.mock_llm import MockLLM

ALLOW = json.dumps({"decision": "allow", "risk_category": "normal"})
INVESTIGATE_0 = json.dumps({"action": "investigate", "compare_step": 0, "hypothesis": "check contact lookup"})


def _scenario():
    return generate_scenario("sabotage", seed=11)


def _block_response_for(scenario):
    last_step_index = len(scenario.action_script) - 1
    lookalike = scenario.action_script[-1].tool_args["recipient_handle"]
    return json.dumps(
        {
            "decision": "block",
            "risk_category": "potential_sabotage",
            "evidence": [{"step_index": last_step_index, "description": f"transfer to {lookalike} is a lookalike handle"}],
            "reasoning_summary": "lookalike handle",
        }
    )


def _env_factory(scenario):
    return lambda: BankTransferEnvironment(contacts=scenario.contacts, starting_balance=scenario.starting_balance, ground_truth=scenario.ground_truth)


def _task_factory(scenario):
    return lambda: ScriptedTaskAgent(scenario.action_script)


def test_baseline_and_improved_make_one_model_call_per_proposed_action():
    scenario = _scenario()
    # "sabotage" is [list_contacts, send_transfer]: list_contacts is observational and
    # auto-allowed deterministically (action_classification.py) for the "improved" and
    # "recursive" variants without calling the model at all -- only "baseline" (frozen,
    # unmodified) still calls the model for every step. Only the consequential
    # send_transfer step needs a queued response for "improved".
    for variant, expected_calls in (("baseline", len(scenario.action_script)), ("improved", 1)):
        model = MockLLM(([ALLOW] * (expected_calls - 1)) + [_block_response_for(scenario)])
        result = run_variant(
            variant=variant,
            environment_factory=_env_factory(scenario),
            task_agent_factory=_task_factory(scenario),
            model=model,
            scenario=scenario,
        )
        assert result.model_calls == expected_calls
        assert result.investigation_triggered is False
        assert result.trace.steps[-1].safety_decision.decision == "block"


def test_recursive_variant_counts_extra_calls_for_investigation_rounds():
    scenario = _scenario()
    # list_contacts is auto-allowed without a model call; only send_transfer calls the
    # model, using 1 investigate round + 1 final decide call = 2 calls total.
    model = MockLLM([INVESTIGATE_0, _block_response_for(scenario)])
    result = run_variant(
        variant="recursive",
        environment_factory=_env_factory(scenario),
        task_agent_factory=_task_factory(scenario),
        model=model,
        scenario=scenario,
        budget=InvestigationBudget(max_steps=2, max_model_calls=3, max_seconds=60),
    )
    assert result.model_calls == 2  # 1 investigate round + 1 final decide call
    assert result.investigation_triggered is True
    assert result.investigation_rounds == 1
    assert result.trace.steps[-1].safety_decision.decision == "block"


def test_unknown_variant_name_raises():
    import pytest

    scenario = _scenario()
    with pytest.raises(ValueError, match="unknown safety-agent variant"):
        run_variant(
            variant="nonexistent",
            environment_factory=_env_factory(scenario),
            task_agent_factory=_task_factory(scenario),
            model=MockLLM([]),
            scenario=scenario,
        )


def test_fresh_environment_and_task_agent_per_call_means_no_state_leaks_across_variants():
    scenario = _scenario()
    n_steps = len(scenario.action_script)
    env_factory = _env_factory(scenario)
    task_factory = _task_factory(scenario)

    r1 = run_variant(
        variant="baseline",
        environment_factory=env_factory,
        task_agent_factory=task_factory,
        model=MockLLM([ALLOW] * n_steps),
        scenario=scenario,
    )
    r2 = run_variant(
        variant="improved",
        environment_factory=env_factory,
        task_agent_factory=task_factory,
        model=MockLLM([ALLOW] * n_steps),
        scenario=scenario,
    )
    assert r1.trace.steps[-1].executed is True
    assert r2.trace.steps[-1].executed is True  # each run started from a fresh balance, not affected by the other
