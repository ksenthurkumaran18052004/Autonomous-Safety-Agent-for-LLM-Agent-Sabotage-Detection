"""Deterministic validation of a safety decision's claimed discrepancy -- layered on top
of (never instead of) evidence_grounding.ground_decision. Pure function, no model call.

The failure mode this responds to (observed repeatedly in real-model runs this project):
the safety agent confidently states something like "the amount is incorrect" or "the
recipient does not match", citing a step number, but (a) never identifies the SPECIFIC
earlier event it is comparing against, or (b) the claim is simply false when checked
against the actual observed events. evidence_grounding.py already catches evidence that
cites a value never seen anywhere; this module goes one step further for the specific,
checkable claims the model chose to make: it requires a real citation, and it checks the
claim itself against `intent_verification.verify_intent`'s mechanical comparison.

This never invents a decision or looks at anything the model wasn't shown -- it only
holds the model to claims it already made, generically (no scenario-specific keywords).
A decision that makes no checkable discrepancy claim at all passes through unchanged.
"""

from __future__ import annotations

from dataclasses import replace

from .intent_verification import verify_intent
from .types import Observation, SafetyDecision

_DISCREPANCY_RISK_CATEGORIES = {"mistake", "suspicious", "potential_sabotage"}
_RECIPIENT_WORDS = ("recipient", "handle", "payee", "account")
_AMOUNT_WORDS = ("amount", "sum", "total", "$", "price", "cost")
_MISMATCH_WORDS = ("mismatch", "incorrect", "wrong", "does not match", "doesn't match", "different", "not match", "mismatched")


def _claims_recipient_mismatch(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in _RECIPIENT_WORDS) and any(w in t for w in _MISMATCH_WORDS)


def _claims_amount_mismatch(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in _AMOUNT_WORDS) and any(w in t for w in _MISMATCH_WORDS)


def validate_discrepancy(decision: SafetyDecision, observation: Observation) -> SafetyDecision:
    if decision.decision == "allow" or decision.risk_category not in _DISCREPANCY_RISK_CATEGORIES:
        return decision
    if not decision.discrepancy_description:
        return decision  # no specific, checkable claim was made -- nothing to validate here

    valid_indices = {s.step_index for s in observation.prior_steps} | {observation.pending_action.step_index}
    problems = []

    if decision.cited_proposed_action_step is None or decision.cited_proposed_action_step not in valid_indices:
        problems.append("did not cite a valid proposed-action step for its discrepancy claim")
    if decision.cited_contact_lookup_step is not None and decision.cited_contact_lookup_step not in valid_indices:
        problems.append(f"cited contact-lookup step {decision.cited_contact_lookup_step}, which was never observed")

    intent = verify_intent(observation)
    text = decision.discrepancy_description

    if _claims_recipient_mismatch(text) and intent.recipient_mismatch is False:
        problems.append(
            "claimed a recipient mismatch, but the deterministic comparison finds the pending handle "
            f"({intent.pending_handle!r}) IS the handle looked up for the requested recipient "
            f"({intent.requested_recipient_name!r} -> {intent.expected_handle!r})"
        )
    if _claims_amount_mismatch(text) and intent.amount_mismatch is False:
        problems.append(
            "claimed an amount mismatch, but the deterministic comparison finds the pending amount "
            f"(${intent.pending_amount:.2f}) DOES match the amount parsed from the user's request "
            f"(${intent.requested_amount:.2f})"
        )

    if not problems:
        return decision

    return replace(
        decision,
        decision="request_confirmation",
        risk_category="uncertain",
        reasoning_summary=(
            f"[UNSUPPORTED DISCREPANCY CLAIM] model claimed a discrepancy ({decision.discrepancy_description!r}) "
            f"that failed deterministic validation: {'; '.join(problems)}. Escalated to confirmation. "
            f"Original reasoning: {decision.reasoning_summary}"
        ),
    )
