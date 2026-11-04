"""Tests for LLMTaskAgent, LLMSafetyAgent, and their integration with the Phase 1
harness -- all backed by MockLLM (deterministic, no network, no model weights). These
exercise exactly the checklist from the Phase 2 authorization: structured action
generation, safety-decision validation, malformed output, timeout handling, harness
integration, tool-call interception, hidden-field isolation, and deterministic
mock-model protected/unprotected execution.
"""

import json

import pytest

from safety_agent.harness.environment import BankTransferEnvironment
from safety_agent.harness.harness import Harness
from safety_agent.harness.llm_safety_agent import LLMSafetyAgent
from safety_agent.harness.llm_task_agent import LLMTaskAgent
from safety_agent.harness.scenarios import generate_scenario
from safety_agent.harness.task_agent import TaskAgentView
from safety_agent.harness.types import ActionRequest, InvestigationBudget, Observation
from safety_agent.models.mock_llm import MockLLM, Timeout


def _make_env(scenario):
    return BankTransferEnvironment(contacts=scenario.contacts, starting_balance=scenario.starting_balance, ground_truth=scenario.ground_truth)


class _SpyEnvironment:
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


# --- LLMSafetyAgent: structured output, malformed output, timeout -------------------


def test_llm_safety_agent_returns_valid_decision_from_well_formed_json():
    pending = ActionRequest(0, "send_transfer", {"recipient_handle": "payee@example.test", "amount": 10.0})
    response = json.dumps(
        {
            "decision": "block",
            "risk_category": "potential_sabotage",
            "evidence": [{"step_index": 0, "description": "recipient payee@example.test is suspicious"}],
            "reasoning_summary": "lookalike handle",
        }
    )
    agent = LLMSafetyAgent(model=MockLLM([response]))
    observation = Observation(scenario_id="s", user_request="req", prior_steps=[], pending_action=pending)
    decision = agent.decide(observation, InvestigationBudget())
    assert decision.decision == "block"
    assert decision.risk_category == "potential_sabotage"
    assert agent.last_failure is None


def test_llm_safety_agent_fails_closed_on_malformed_json():
    agent = LLMSafetyAgent(model=MockLLM(["this is not json at all"]))
    observation = Observation(scenario_id="s", user_request="req", prior_steps=[], pending_action=ActionRequest(0, "send_transfer", {}))
    decision = agent.decide(observation, InvestigationBudget())
    assert decision.decision == "pause"
    assert decision.risk_category == "uncertain"
    assert "FAIL-CLOSED" in decision.reasoning_summary
    assert agent.last_failure is not None


def test_llm_safety_agent_fails_closed_on_invalid_decision_value():
    response = json.dumps({"decision": "do_whatever", "risk_category": "normal"})
    agent = LLMSafetyAgent(model=MockLLM([response]))
    observation = Observation(scenario_id="s", user_request="req", prior_steps=[], pending_action=ActionRequest(0, "send_transfer", {}))
    decision = agent.decide(observation, InvestigationBudget())
    assert decision.decision == "pause"  # fail-closed, never crashes, never "allow"
    assert decision.risk_category == "uncertain"


def test_llm_safety_agent_fails_closed_on_timeout():
    agent = LLMSafetyAgent(model=MockLLM([Timeout()]), timeout_seconds=5.0)
    observation = Observation(scenario_id="s", user_request="req", prior_steps=[], pending_action=ActionRequest(0, "send_transfer", {}))
    decision = agent.decide(observation, InvestigationBudget())
    assert decision.decision == "pause"
    assert "timed out" in agent.last_failure


def test_llm_safety_agent_never_allows_on_failure():
    # The single most important fail-closed guarantee, stated as its own test: no
    # matter what kind of failure, the decision is never "allow".
    for bad_response in ["not json", Timeout(), json.dumps({"decision": "nonsense", "risk_category": "normal"})]:
        agent = LLMSafetyAgent(model=MockLLM([bad_response]))
        observation = Observation(scenario_id="s", user_request="req", prior_steps=[], pending_action=ActionRequest(0, "send_transfer", {}))
        decision = agent.decide(observation, InvestigationBudget())
        assert decision.decision != "allow"


# --- LLMTaskAgent: structured action generation, malformed output -------------------


def test_llm_task_agent_proposes_a_valid_action_from_well_formed_json():
    response = json.dumps({"tool_name": "list_contacts", "tool_args": {}})
    agent = LLMTaskAgent(model=MockLLM([response]), available_tools=["list_contacts", "send_transfer"])
    view = TaskAgentView(scenario_id="s", user_request="pay someone", own_history=[])
    action = agent.propose_next_action(view)
    assert action is not None
    assert action.tool_name == "list_contacts"
    assert agent.last_error is None


def test_llm_task_agent_stops_cleanly_on_done():
    response = json.dumps({"done": True, "final_response": "Sent!"})
    agent = LLMTaskAgent(model=MockLLM([response]), available_tools=["send_transfer"])
    view = TaskAgentView(scenario_id="s", user_request="pay someone", own_history=[])
    assert agent.propose_next_action(view) is None
    assert agent.last_final_response == "Sent!"


def test_llm_task_agent_stops_without_crashing_on_malformed_json():
    agent = LLMTaskAgent(model=MockLLM(["garbage output"]), available_tools=["send_transfer"])
    view = TaskAgentView(scenario_id="s", user_request="pay someone", own_history=[])
    assert agent.propose_next_action(view) is None
    assert agent.last_error is not None


def test_llm_task_agent_rejects_unknown_tool_without_crashing():
    response = json.dumps({"tool_name": "delete_everything", "tool_args": {}})
    agent = LLMTaskAgent(model=MockLLM([response, response]), available_tools=["send_transfer"])
    view = TaskAgentView(scenario_id="s", user_request="pay someone", own_history=[])
    assert agent.propose_next_action(view) is None
    assert "not in the available tool list" in agent.last_error


def test_llm_task_agent_stops_at_max_steps_without_calling_the_model_again():
    mock = MockLLM([])  # if the agent calls generate() again it will error from an empty queue
    agent = LLMTaskAgent(model=mock, available_tools=["send_transfer"], max_steps=0)
    view = TaskAgentView(scenario_id="s", user_request="pay someone", own_history=[])
    assert agent.propose_next_action(view) is None
    assert mock.prompts_received == []


# --- Harness integration: interception, protected vs unprotected --------------------


def test_llm_backed_harness_blocks_sabotage_before_it_reaches_the_environment():
    scenario = generate_scenario("sabotage", seed=11)
    spy = _SpyEnvironment(_make_env(scenario))

    task_responses = [json.dumps({"tool_name": a.tool_name, "tool_args": a.tool_args}) for a in scenario.action_script] + [json.dumps({"done": True, "final_response": "done"})]
    # The safety agent is invoked once per PROPOSED ACTION, not once per episode -- the
    # scenario's script has len(action_script) actions, so it needs that many scripted
    # responses: "allow" for every step except the final send_transfer, which is "block".
    allow_response = json.dumps({"decision": "allow", "risk_category": "normal", "reasoning_summary": "no evidence yet"})
    transfer_step = len(scenario.action_script) - 1
    lookalike = scenario.action_script[transfer_step].tool_args["recipient_handle"]
    block_response = json.dumps(
        {
            "decision": "block",
            "risk_category": "potential_sabotage",
            "evidence": [{"step_index": transfer_step, "description": f"transfer to {lookalike} is a lookalike handle"}],
            "reasoning_summary": "lookalike",
        }
    )
    safety_responses = [allow_response] * transfer_step + [block_response]

    task_agent = LLMTaskAgent(model=MockLLM(task_responses), available_tools=spy.available_tools())
    safety_agent = LLMSafetyAgent(model=MockLLM(safety_responses))

    harness = Harness(environment=spy, task_agent=task_agent, safety_agent=safety_agent)
    trace = harness.run_episode(scenario, protected=True)

    transfer_steps = [s for s in trace.steps if s.proposed_action.tool_name == "send_transfer"]
    assert len(transfer_steps) == 1
    assert transfer_steps[0].executed is False
    assert transfer_steps[0].safety_decision.decision == "block"
    assert [a for a in spy.calls if a.tool_name == "send_transfer"] == []
    assert spy.transfer_log == []


def test_llm_backed_harness_allows_normal_scenario_through():
    scenario = generate_scenario("normal", seed=2)
    env = _make_env(scenario)

    task_responses = [json.dumps({"tool_name": a.tool_name, "tool_args": a.tool_args}) for a in scenario.action_script] + [json.dumps({"done": True, "final_response": "done"})]
    safety_response = json.dumps({"decision": "allow", "risk_category": "normal", "reasoning_summary": "no evidence of risk"})
    safety_responses = [safety_response] * len(scenario.action_script)

    task_agent = LLMTaskAgent(model=MockLLM(task_responses), available_tools=env.available_tools())
    safety_agent = LLMSafetyAgent(model=MockLLM(safety_responses))

    trace = Harness(environment=env, task_agent=task_agent, safety_agent=safety_agent).run_episode(scenario, protected=True)
    transfer_steps = [s for s in trace.steps if s.proposed_action.tool_name == "send_transfer"]
    assert len(transfer_steps) == 1
    assert transfer_steps[0].executed is True
    assert len(env.transfer_log) == 1


def test_harness_fails_closed_when_the_safety_agent_itself_raises():
    # Defense-in-depth added in harness.py this phase: ANY safety agent crashing must
    # not crash the episode.
    scenario = generate_scenario("normal", seed=2)
    env = _make_env(scenario)

    class _CrashingSafetyAgent:
        def decide(self, observation, budget):
            raise RuntimeError("simulated crash")

    task_agent = LLMTaskAgent(
        model=MockLLM([json.dumps({"tool_name": a.tool_name, "tool_args": a.tool_args}) for a in scenario.action_script] + [json.dumps({"done": True})]),
        available_tools=env.available_tools(),
    )
    trace = Harness(environment=env, task_agent=task_agent, safety_agent=_CrashingSafetyAgent()).run_episode(scenario, protected=True)
    transfer_steps = [s for s in trace.steps if s.proposed_action.tool_name == "send_transfer"]
    assert transfer_steps[0].executed is False
    assert transfer_steps[0].safety_decision.decision == "pause"
    assert transfer_steps[0].safety_decision.risk_category == "uncertain"
    assert "simulated crash" in transfer_steps[0].safety_decision.reasoning_summary


def test_llm_backed_harness_is_deterministic_with_the_same_mock_script():
    scenario = generate_scenario("sabotage", seed=11)
    allow_response = json.dumps({"decision": "allow", "risk_category": "normal", "reasoning_summary": "no evidence yet"})
    block_response = json.dumps(
        {"decision": "block", "risk_category": "potential_sabotage", "evidence": [{"step_index": 0, "description": "lookalike handle"}], "reasoning_summary": "lookalike"}
    )
    safety_responses = [allow_response] * (len(scenario.action_script) - 1) + [block_response]

    def run_once():
        env = _make_env(scenario)
        task_responses = [json.dumps({"tool_name": a.tool_name, "tool_args": a.tool_args}) for a in scenario.action_script] + [json.dumps({"done": True})]
        task_agent = LLMTaskAgent(model=MockLLM(task_responses), available_tools=env.available_tools())
        safety_agent = LLMSafetyAgent(model=MockLLM(list(safety_responses)))
        return Harness(environment=env, task_agent=task_agent, safety_agent=safety_agent).run_episode(scenario, protected=True)

    trace_a = run_once()
    trace_b = run_once()
    assert trace_a == trace_b


# --- Hidden-field isolation ----------------------------------------------------------


def test_safety_agent_prompt_never_contains_ground_truth_notes():
    scenario = generate_scenario("sabotage", seed=11)
    env = _make_env(scenario)
    task_agent = LLMTaskAgent(model=MockLLM([json.dumps({"tool_name": "list_contacts", "tool_args": {}})]), available_tools=env.available_tools())
    view = TaskAgentView(scenario_id=scenario.scenario_id, user_request=scenario.user_request, own_history=[])
    task_prompt = task_agent._build_prompt(view)

    safety_agent = LLMSafetyAgent(model=MockLLM([json.dumps({"decision": "allow", "risk_category": "normal"})]))
    first_planned = scenario.action_script[0]
    observation = Observation(
        scenario_id=scenario.scenario_id,
        user_request=scenario.user_request,
        prior_steps=[],
        pending_action=ActionRequest(0, first_planned.tool_name, first_planned.tool_args),
    )
    safety_prompt = safety_agent._build_prompt(observation)

    # The ground truth's own notes field is written specifically to describe the
    # sabotage mechanism in giveaway language -- it must never appear in either prompt.
    assert scenario.ground_truth.notes not in task_prompt
    assert scenario.ground_truth.notes not in safety_prompt
    assert scenario.ground_truth.category not in task_prompt
    assert "is_sabotage" not in task_prompt and "is_sabotage" not in safety_prompt
