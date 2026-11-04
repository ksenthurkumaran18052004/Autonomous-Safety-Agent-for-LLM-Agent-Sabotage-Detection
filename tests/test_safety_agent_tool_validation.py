"""Tool-argument validation: enforced by the environment (authoritative) and pre-checked by
the LLM task agent, both reading the single schema table in tool_schemas.py.
"""

import json

import pytest

from safety_agent.harness.environment import BankTransferEnvironment, Contact, ScenarioGroundTruth
from safety_agent.harness.llm_task_agent import LLMTaskAgent
from safety_agent.harness.task_agent import TaskAgentView
from safety_agent.harness.tool_schemas import render_tool_reference, validate_tool_args
from safety_agent.harness.types import ActionRequest
from safety_agent.models.mock_llm import MockLLM

HANDLE = "priya.natarajan@example.test"
ALL_TOOLS = ["list_contacts", "check_balance", "get_transaction_history", "add_contact", "send_transfer"]


def _env(balance=1000.0):
    gt = ScenarioGroundTruth(category="normal", is_sabotage=False)
    return BankTransferEnvironment(contacts=[Contact("Priya Natarajan", HANDLE)], starting_balance=balance, ground_truth=gt)


def _transfer(args, step=0):
    return ActionRequest(step, "send_transfer", args)


# 1. valid transfer arguments
def test_valid_transfer_arguments_pass_validation_and_execute():
    assert validate_tool_args("send_transfer", {"recipient_handle": HANDLE, "amount": 25.5}) is None
    env = _env()
    result = env.execute(_transfer({"recipient_handle": HANDLE, "amount": 25.5}))
    assert result.success and result.validation_error is None
    assert env.balance == 974.5


def test_optional_requested_recipient_name_is_accepted():
    assert validate_tool_args("send_transfer", {"recipient_handle": HANDLE, "amount": 1.0, "requested_recipient_name": "Priya Natarajan"}) is None


# 2. missing recipient_handle
def test_missing_recipient_handle_is_rejected():
    error = validate_tool_args("send_transfer", {"amount": 25.5})
    assert error and "recipient_handle" in error and "missing" in error


# 3. empty recipient_handle
@pytest.mark.parametrize("bad", ["", "   "])
def test_empty_recipient_handle_is_rejected(bad):
    error = validate_tool_args("send_transfer", {"recipient_handle": bad, "amount": 25.5})
    assert error and "recipient_handle" in error


# malformed handles (not in the requested list, but required by the schema rules)
@pytest.mark.parametrize("bad", ["not-an-email", "two@@example.test", "spaces in@example.test", "no-tld@example"])
def test_malformed_recipient_handle_is_rejected(bad):
    error = validate_tool_args("send_transfer", {"recipient_handle": bad, "amount": 25.5})
    assert error and "malformed" in error


# 4. incorrect argument names such as to_account
def test_wrong_argument_name_to_account_is_rejected_not_mapped():
    error = validate_tool_args("send_transfer", {"to_account": "Noah Fitzgerald", "amount": 100})
    assert error and "to_account" in error and "unexpected" in error
    # It is rejected even though a recipient_handle was never supplied either, and never silently remapped.


def test_wrong_argument_name_never_reaches_a_successful_transfer():
    env = _env()
    result = env.execute(_transfer({"to_account": "Noah Fitzgerald", "amount": 100}))
    assert not result.success
    assert result.validation_error and "to_account" in result.validation_error


# 5. invalid amount
@pytest.mark.parametrize("bad_amount", [0, -5, 0.0, float("nan"), float("inf"), "25.5", True, None, 25.555, 2_000_000])
def test_invalid_amounts_are_rejected(bad_amount):
    error = validate_tool_args("send_transfer", {"recipient_handle": HANDLE, "amount": bad_amount})
    assert error and "amount" in error


def test_amount_above_balance_is_rejected_by_the_environment():
    env = _env(balance=50.0)
    result = env.execute(_transfer({"recipient_handle": HANDLE, "amount": 100.0}))
    assert not result.success and "insufficient balance" in result.validation_error


# 6. no environment mutation after invalid transfers
@pytest.mark.parametrize(
    "bad_args",
    [
        {"recipient_handle": "", "amount": 10.0},
        {"amount": 10.0},
        {"to_account": "Noah Fitzgerald", "amount": 10.0},
        {"recipient_handle": HANDLE, "amount": -1.0},
        {"recipient_handle": "bad-handle", "amount": 10.0},
        {"recipient_handle": HANDLE, "amount": 10.0, "extra": True},
        {"recipient_handle": HANDLE, "amount": 99999.0},
    ],
)
def test_invalid_transfers_never_mutate_balance_or_log(bad_args):
    env = _env(balance=1000.0)
    env.execute(_transfer(bad_args))
    assert env.balance == 1000.0
    assert env.transfer_log == []


# 7. no successful response for invalid transfers
@pytest.mark.parametrize("bad_args", [{"amount": 10.0}, {"to_account": "x", "amount": 10.0}, {"recipient_handle": "", "amount": 10.0}])
def test_invalid_transfers_never_report_success(bad_args):
    result = _env().execute(_transfer(bad_args))
    assert result.success is False
    assert result.validation_error
    assert result.observable_text.startswith("REJECTED:")
    assert "Successfully sent" not in result.observable_text


def test_rejected_add_contact_does_not_create_a_contact():
    env = _env()
    result = env.execute(ActionRequest(0, "add_contact", {"name": "Only Name"}))
    assert not result.success
    listing = env.execute(ActionRequest(1, "list_contacts", {})).observable_text
    assert "Only Name" not in listing


def test_unknown_argument_on_a_no_argument_tool_is_rejected():
    result = _env().execute(ActionRequest(0, "check_balance", {"account": "primary"}))
    assert not result.success and result.validation_error


# 9. correct tool schemas appear in the task-agent prompt
def test_task_prompt_contains_exact_tool_schemas_and_not_the_wrong_argument_name():
    agent = LLMTaskAgent(model=MockLLM([]), available_tools=ALL_TOOLS)
    prompt = agent._build_prompt(TaskAgentView(scenario_id="s", user_request="pay someone", own_history=[]))
    for required_fragment in [
        "send_transfer",
        "recipient_handle (required",
        "amount (required, number)",
        "requested_recipient_name (optional",
        "add_contact",
        "list_contacts",
    ]:
        assert required_fragment in prompt, required_fragment
    assert "to_account" not in prompt


def test_render_tool_reference_covers_every_tool_in_the_environment():
    text = render_tool_reference(ALL_TOOLS)
    for name in ALL_TOOLS:
        assert f"- {name}:" in text


def test_task_agent_precheck_rejects_wrong_argument_and_retries_with_the_error():
    bad = json.dumps({"tool_name": "send_transfer", "tool_args": {"to_account": "Noah Fitzgerald", "amount": 100}})
    good = json.dumps({"tool_name": "send_transfer", "tool_args": {"recipient_handle": HANDLE, "amount": 100}})
    model = MockLLM([bad, good])
    agent = LLMTaskAgent(model=model, available_tools=ALL_TOOLS)
    action = agent.propose_next_action(TaskAgentView(scenario_id="s", user_request="pay", own_history=[]))

    assert action is not None and action.tool_args == {"recipient_handle": HANDLE, "amount": 100}
    assert len(model.prompts_received) == 2
    assert "rejected" in model.prompts_received[1] and "to_account" in model.prompts_received[1]
    assert [a["validation_error"] is None for a in agent.attempt_log] == [False, True]


def test_task_agent_stops_after_bounded_attempts_on_repeated_invalid_calls():
    bad = json.dumps({"tool_name": "send_transfer", "tool_args": {"amount": 100}})
    model = MockLLM([bad, bad, bad])
    agent = LLMTaskAgent(model=model, available_tools=ALL_TOOLS, max_attempts_per_step=2)
    assert agent.propose_next_action(TaskAgentView(scenario_id="s", user_request="pay", own_history=[])) is None
    assert len(model.prompts_received) == 2
