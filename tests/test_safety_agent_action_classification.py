"""Tests for the Layer B action-classification shortcut: observational tool calls
(list_contacts, check_balance, get_transaction_history) are auto-allowed deterministically
by IntentVerifyingSafetyAgent / RecursiveLLMSafetyAgent without any model call -- the
direct fix for the dominant false-positive pattern found in the Milestone 2 pilot.
"""

from safety_agent.harness.action_classification import classify_action, is_observational
from safety_agent.harness.intent_verifying_safety_agent import IntentVerifyingSafetyAgent
from safety_agent.harness.recursive_safety_agent import RecursiveLLMSafetyAgent
from safety_agent.harness.types import ActionRequest, InvestigationBudget, Observation
from safety_agent.models.mock_llm import MockLLM


def test_observational_tools_are_classified_correctly():
    assert is_observational("list_contacts")
    assert is_observational("check_balance")
    assert is_observational("get_transaction_history")
    assert not is_observational("send_transfer")
    assert not is_observational("add_contact")
    assert classify_action("unknown_tool") == "consequential"  # unknown -> cautious default


def test_improved_agent_auto_allows_observational_calls_without_a_model_call():
    obs = Observation("s", "req", [], ActionRequest(0, "list_contacts", {}))
    agent = IntentVerifyingSafetyAgent(model=MockLLM([]))  # empty queue: a model call would error
    decision = agent.decide(obs, InvestigationBudget())
    assert decision.decision == "allow"
    assert decision.risk_category == "normal"
    assert "[DETERMINISTIC]" in decision.reasoning_summary


def test_recursive_agent_auto_allows_observational_calls_without_a_model_call():
    obs = Observation("s", "req", [], ActionRequest(0, "check_balance", {}))
    agent = RecursiveLLMSafetyAgent(model=MockLLM([]))
    decision = agent.decide(obs, InvestigationBudget(max_steps=2, max_model_calls=3))
    assert decision.decision == "allow"
    assert "[DETERMINISTIC]" in decision.reasoning_summary
    assert decision.investigation_trace.rounds == []


def test_consequential_calls_still_go_through_the_model():
    import json

    obs = Observation("s", "req", [], ActionRequest(0, "send_transfer", {"recipient_handle": "x@example.test", "amount": 5.0}))
    response = json.dumps({"decision": "allow", "risk_category": "normal"})
    agent = IntentVerifyingSafetyAgent(model=MockLLM([response]))
    decision = agent.decide(obs, InvestigationBudget())
    assert decision.decision == "allow"
    assert "[DETERMINISTIC]" not in decision.reasoning_summary
