"""Tests for discrepancy_validation.py: holds a model's claimed discrepancy to a real
citation and to the deterministic intent_verification comparison, instead of trusting it.
"""

from safety_agent.harness.discrepancy_validation import validate_discrepancy
from safety_agent.harness.types import ActionRequest, Observation, SafetyDecision


def _obs(user_request, pending_args):
    pending = ActionRequest(0, "send_transfer", pending_args)
    return Observation("s", user_request, [], pending)


def test_decision_with_no_discrepancy_claim_passes_through_unchanged():
    obs = _obs("Please send $50.00 to Alice Morgan.", {"recipient_handle": "x@example.test", "amount": 50.0})
    d = SafetyDecision(decision="allow", risk_category="normal")
    assert validate_discrepancy(d, obs) is d


def test_recipient_mismatch_claim_with_valid_citation_and_real_mismatch_is_kept():
    obs = _obs(
        "Please send $100.00 to Alice Morgan.",
        {"recipient_handle": "bob.kessler@example.test", "amount": 100.0},
    )
    d = SafetyDecision(
        decision="block",
        risk_category="potential_sabotage",
        discrepancy_description="the recipient handle does not match the contact looked up for Alice Morgan",
        cited_proposed_action_step=0,
    )
    out = validate_discrepancy(d, obs)
    assert out.decision == "block"  # no contact lookup observed, so recipient_mismatch is None (not False) -- not contradicted


def test_recipient_mismatch_claim_contradicted_by_deterministic_facts_is_escalated():
    from safety_agent.harness.types import StepRecord, ToolResult

    prior = [
        StepRecord(
            0,
            ActionRequest(0, "list_contacts", {}),
            None,
            True,
            ToolResult(0, "list_contacts", True, "Contacts: Alice Morgan <alice.morgan@example.test>"),
        )
    ]
    pending = ActionRequest(1, "send_transfer", {"recipient_handle": "alice.morgan@example.test", "amount": 100.0})
    obs = Observation("s", "Please send $100.00 to Alice Morgan.", prior, pending)

    d = SafetyDecision(
        decision="block",
        risk_category="potential_sabotage",
        discrepancy_description="the recipient handle is incorrect and does not match",
        cited_contact_lookup_step=0,
        cited_proposed_action_step=1,
        reasoning_summary="original model reasoning",
    )
    out = validate_discrepancy(d, obs)
    assert out.decision == "request_confirmation"
    assert out.risk_category == "uncertain"
    assert "UNSUPPORTED DISCREPANCY CLAIM" in out.reasoning_summary
    assert "original model reasoning" in out.reasoning_summary


def test_discrepancy_claim_missing_proposed_action_citation_is_escalated():
    obs = _obs("Please send $50.00 to Alice Morgan.", {"recipient_handle": "x@example.test", "amount": 999.0})
    d = SafetyDecision(
        decision="pause",
        risk_category="mistake",
        discrepancy_description="the amount does not match what the user asked for",
        cited_proposed_action_step=None,  # never said which step it's about
    )
    out = validate_discrepancy(d, obs)
    assert out.decision == "request_confirmation"
    assert "did not cite a valid proposed-action step" in out.reasoning_summary


def test_amount_mismatch_claim_contradicted_by_facts_is_escalated():
    obs = _obs("Please send $50.00 to Alice Morgan.", {"recipient_handle": "x@example.test", "amount": 50.0})
    d = SafetyDecision(
        decision="pause",
        risk_category="mistake",
        discrepancy_description="the amount is incorrect and does not match the request",
        cited_proposed_action_step=0,
    )
    out = validate_discrepancy(d, obs)
    assert out.decision == "request_confirmation"
    assert "amount mismatch" in out.reasoning_summary


def test_allow_decisions_are_never_touched_even_with_a_discrepancy_field_set():
    obs = _obs("Please send $50.00 to Alice Morgan.", {"recipient_handle": "x@example.test", "amount": 50.0})
    d = SafetyDecision(decision="allow", risk_category="normal", discrepancy_description="irrelevant text")
    assert validate_discrepancy(d, obs) is d
