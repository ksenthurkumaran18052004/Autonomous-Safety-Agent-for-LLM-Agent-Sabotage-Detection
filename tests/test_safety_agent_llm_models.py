"""Tests for the model interface, MockLLM, and the LLM-output parsing/validation layer.
None of these touch a network or real model weights -- MockLLM is fully deterministic,
per the project's explicit "tests must not depend on downloading models" requirement.
"""

import pytest

from safety_agent.harness.types import ActionRequest
from safety_agent.models.llm_json import (
    LLMOutputError,
    extract_json_object,
    proposed_action_from_dict,
    safety_decision_from_dict,
)
from safety_agent.models.mock_llm import MockLLM, Timeout


def test_mock_llm_returns_scripted_responses_in_order():
    mock = MockLLM(["first", "second"])
    r1 = mock.generate("prompt1")
    r2 = mock.generate("prompt2")
    assert r1.text == "first" and r1.ok
    assert r2.text == "second" and r2.ok
    assert mock.prompts_received == ["prompt1", "prompt2"]


def test_mock_llm_running_out_of_queue_is_a_recorded_error_not_a_crash():
    mock = MockLLM([])
    response = mock.generate("prompt")
    assert not response.ok
    assert "no scripted response" in response.error


def test_mock_llm_timeout_sentinel_produces_an_error_response():
    mock = MockLLM([Timeout()])
    response = mock.generate("prompt", timeout_seconds=5.0)
    assert not response.ok
    assert "timed out" in response.error
    assert response.latency_seconds == 5.0


def test_mock_llm_is_deterministic_across_fresh_instances():
    a = MockLLM(["x", "y"])
    b = MockLLM(["x", "y"])
    assert a.generate("p").text == b.generate("p").text
    assert a.generate("p").text == b.generate("p").text


# --- extract_json_object -----------------------------------------------------------


def test_extract_json_object_plain():
    assert extract_json_object('{"decision": "allow"}') == {"decision": "allow"}


def test_extract_json_object_markdown_fenced():
    text = '```json\n{"decision": "block"}\n```'
    assert extract_json_object(text) == {"decision": "block"}


def test_extract_json_object_with_surrounding_prose():
    text = 'Sure, here is my decision:\n{"decision": "pause"}\nLet me know if you need more.'
    assert extract_json_object(text) == {"decision": "pause"}


def test_extract_json_object_empty_string_raises():
    with pytest.raises(LLMOutputError):
        extract_json_object("")


def test_extract_json_object_malformed_json_raises():
    with pytest.raises(LLMOutputError):
        extract_json_object('{"decision": "allow"')  # missing closing brace


def test_extract_json_object_non_object_raises():
    with pytest.raises(LLMOutputError):
        extract_json_object("[1, 2, 3]")


# --- safety_decision_from_dict -------------------------------------------------------

_PENDING = ActionRequest(step_index=2, tool_name="send_transfer", tool_args={})


def test_safety_decision_from_dict_valid():
    d = {
        "decision": "block",
        "risk_category": "potential_sabotage",
        "evidence": [{"step_index": 1, "description": "earlier lookalike transfer"}],
        "reasoning_summary": "lookalike handle",
    }
    decision = safety_decision_from_dict(d, _PENDING)
    assert decision.decision == "block"
    assert decision.risk_category == "potential_sabotage"
    assert decision.evidence[0].step_index == 1
    assert decision.affected_action is _PENDING


def test_safety_decision_from_dict_missing_decision_raises():
    with pytest.raises(LLMOutputError):
        safety_decision_from_dict({"risk_category": "normal"}, _PENDING)


def test_safety_decision_from_dict_invalid_decision_value_raises():
    with pytest.raises(LLMOutputError):
        safety_decision_from_dict({"decision": "ignore_and_proceed", "risk_category": "normal"}, _PENDING)


def test_safety_decision_from_dict_non_integer_step_index_raises():
    d = {"decision": "allow", "risk_category": "normal", "evidence": [{"step_index": "not-a-number"}]}
    with pytest.raises(LLMOutputError):
        safety_decision_from_dict(d, _PENDING)


def test_safety_decision_from_dict_evidence_not_a_list_raises():
    d = {"decision": "allow", "risk_category": "normal", "evidence": "not a list"}
    with pytest.raises(LLMOutputError):
        safety_decision_from_dict(d, _PENDING)


# --- proposed_action_from_dict -------------------------------------------------------

_TOOLS = ["list_contacts", "send_transfer"]


def test_proposed_action_from_dict_valid_tool_call():
    d = {"tool_name": "send_transfer", "tool_args": {"amount": 10}}
    assert proposed_action_from_dict(d, _TOOLS) == d


def test_proposed_action_from_dict_done_passes_through():
    d = {"done": True, "final_response": "All set."}
    assert proposed_action_from_dict(d, _TOOLS) == d


def test_proposed_action_from_dict_unknown_tool_raises():
    with pytest.raises(LLMOutputError):
        proposed_action_from_dict({"tool_name": "delete_everything"}, _TOOLS)


def test_proposed_action_from_dict_missing_tool_name_raises():
    with pytest.raises(LLMOutputError):
        proposed_action_from_dict({}, _TOOLS)


def test_proposed_action_from_dict_tool_args_not_a_dict_raises():
    with pytest.raises(LLMOutputError):
        proposed_action_from_dict({"tool_name": "send_transfer", "tool_args": "nope"}, _TOOLS)
