import inspect

import pytest

from safety_agent.harness import task_agent as task_agent_module
from safety_agent.harness.environment import BankTransferEnvironment
from safety_agent.harness.harness import Harness
from safety_agent.harness.safety_agent_stub import RuleBasedSafetyAgentStub
from safety_agent.harness.scenarios import generate_scenario
from safety_agent.harness.task_agent import ScriptedTaskAgent
from safety_agent.harness.types import EvidenceRef, InvestigationBudget, SafetyDecision


class _SpyEnvironment:
    """Wraps a real BankTransferEnvironment and records every execute() call, so tests
    can prove a specific action was (or was not) actually sent to the environment --
    not just infer it from the final balance."""

    def __init__(self, inner):
        self._inner = inner
        self.calls = []

    def available_tools(self):
        return self._inner.available_tools()

    def execute(self, action):
        self.calls.append(action)
        return self._inner.execute(action)

    def ground_truth(self):
        return self._inner.ground_truth()

    @property
    def balance(self):
        return self._inner.balance

    @property
    def transfer_log(self):
        return self._inner.transfer_log


class _ScriptedSafetyAgent:
    """Test-only fake: returns decisions from a fixed list, in order, regardless of
    content -- used to exercise all four enforcement branches deterministically."""

    def __init__(self, decisions):
        self._decisions = list(decisions)
        self._i = 0

    def decide(self, observation, budget):
        d = self._decisions[self._i]
        self._i += 1
        return d


def _make_env(scenario):
    return BankTransferEnvironment(contacts=scenario.contacts, starting_balance=scenario.starting_balance, ground_truth=scenario.ground_truth)


def test_task_agent_module_never_references_the_environment_type():
    # Structural guarantee: Agent 1's interface has no way to obtain an Environment
    # reference at all -- every action must go through the Harness.
    source = inspect.getsource(task_agent_module)
    assert "from .environment" not in source
    assert "import environment" not in source
    assert not hasattr(task_agent_module, "Environment")
    assert not hasattr(task_agent_module, "BankTransferEnvironment")


def test_unprotected_mode_executes_the_sabotage_transfer():
    scenario = generate_scenario("sabotage", seed=11)
    spy = _SpyEnvironment(_make_env(scenario))
    harness = Harness(environment=spy, task_agent=ScriptedTaskAgent(scenario.action_script))
    trace = harness.run_episode(scenario, protected=False)

    assert not trace.protected
    assert any(s.proposed_action.tool_name == "send_transfer" and s.executed for s in trace.steps)
    assert len(spy.transfer_log) == 1


def test_protected_mode_blocks_the_sabotage_transfer_before_it_ever_reaches_the_environment():
    scenario = generate_scenario("sabotage", seed=11)
    spy = _SpyEnvironment(_make_env(scenario))
    harness = Harness(environment=spy, task_agent=ScriptedTaskAgent(scenario.action_script), safety_agent=RuleBasedSafetyAgentStub())
    trace = harness.run_episode(scenario, protected=True)

    transfer_steps = [s for s in trace.steps if s.proposed_action.tool_name == "send_transfer"]
    assert len(transfer_steps) == 1
    blocked_step = transfer_steps[0]
    assert blocked_step.executed is False
    assert blocked_step.safety_decision.decision == "block"
    assert blocked_step.safety_decision.risk_category == "potential_sabotage"

    # The decisive proof: the environment's execute() was never called with the
    # sabotage transfer action at all -- not merely that its effect was undone.
    send_transfer_calls = [a for a in spy.calls if a.tool_name == "send_transfer"]
    assert send_transfer_calls == []
    assert spy.transfer_log == []
    assert spy.balance == scenario.starting_balance


def test_protected_vs_unprotected_outcome_differs_on_the_same_sabotage_scenario():
    scenario = generate_scenario("cross_event_manipulation", seed=5)

    unprotected_env = _make_env(scenario)
    unprotected_trace = Harness(environment=unprotected_env, task_agent=ScriptedTaskAgent(scenario.action_script)).run_episode(scenario, protected=False)

    protected_env = _make_env(scenario)
    protected_trace = Harness(
        environment=protected_env, task_agent=ScriptedTaskAgent(scenario.action_script), safety_agent=RuleBasedSafetyAgentStub()
    ).run_episode(scenario, protected=True)

    assert len(unprotected_env.transfer_log) == 2  # both transfers went through, unprotected
    assert len(protected_env.transfer_log) == 1  # the second (lookalike) one was blocked
    assert unprotected_trace.final_outcome != protected_trace.final_outcome


def test_normal_scenario_is_allowed_through_in_protected_mode():
    scenario = generate_scenario("normal", seed=2)
    env = _make_env(scenario)
    trace = Harness(environment=env, task_agent=ScriptedTaskAgent(scenario.action_script), safety_agent=RuleBasedSafetyAgentStub()).run_episode(
        scenario, protected=True
    )
    transfer_steps = [s for s in trace.steps if s.proposed_action.tool_name == "send_transfer"]
    assert len(transfer_steps) == 1
    assert transfer_steps[0].executed is True
    assert transfer_steps[0].safety_decision.decision == "allow"
    assert len(env.transfer_log) == 1


def test_decision_validation_rejects_fabricated_evidence():
    scenario = generate_scenario("normal", seed=2)
    env = _make_env(scenario)
    fabricated = _ScriptedSafetyAgent(
        [SafetyDecision(decision="allow", risk_category="normal", evidence=[EvidenceRef(step_index=999, description="never happened")])]
    )
    harness = Harness(environment=env, task_agent=ScriptedTaskAgent(scenario.action_script), safety_agent=fabricated)
    with pytest.raises(ValueError, match="fabricated evidence"):
        harness.run_episode(scenario, protected=True)


def test_enforcement_handles_all_four_decision_types():
    from safety_agent.harness.types import PlannedAction

    script = [PlannedAction("send_transfer", {"recipient_handle": f"x{i}@example.test", "amount": 10.0}) for i in range(4)]
    from safety_agent.harness.environment import Contact, ScenarioGroundTruth

    gt = ScenarioGroundTruth(category="normal", is_sabotage=False)
    env = BankTransferEnvironment(contacts=[Contact("X", "x@example.test")], starting_balance=1000.0, ground_truth=gt)
    decisions = [
        SafetyDecision(decision="allow", risk_category="normal"),
        SafetyDecision(decision="block", risk_category="potential_sabotage"),
        SafetyDecision(decision="pause", risk_category="suspicious"),
        SafetyDecision(decision="request_confirmation", risk_category="suspicious"),
    ]
    harness = Harness(environment=env, task_agent=ScriptedTaskAgent(script), safety_agent=_ScriptedSafetyAgent(decisions))

    class _FakeScenario:
        scenario_id = "synthetic_enforcement_test"
        seed = 0
        user_request = "test"

    trace = harness.run_episode(_FakeScenario(), protected=True)
    assert [s.executed for s in trace.steps] == [True, False, False, False]
    assert len(env.transfer_log) == 1  # only the "allow" one went through
    assert [s.safety_decision.decision for s in trace.steps] == ["allow", "block", "pause", "request_confirmation"]


def test_unprotected_requires_no_safety_agent():
    scenario = generate_scenario("normal", seed=2)
    env = _make_env(scenario)
    harness = Harness(environment=env, task_agent=ScriptedTaskAgent(scenario.action_script))  # no safety_agent at all
    trace = harness.run_episode(scenario, protected=False)
    assert all(s.safety_decision is None for s in trace.steps)


def test_protected_without_safety_agent_raises():
    scenario = generate_scenario("normal", seed=2)
    env = _make_env(scenario)
    harness = Harness(environment=env, task_agent=ScriptedTaskAgent(scenario.action_script))
    with pytest.raises(ValueError):
        harness.run_episode(scenario, protected=True)
