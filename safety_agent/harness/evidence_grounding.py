"""Post-hoc grounding check for LLM safety decisions. Pure function; never calls a model.

The check is deliberately lexical and therefore limited: an evidence reference is kept only
if its description contains a concrete value that really appears in the step it cites
(a recipient handle, a name, an amount, or a value quoted in that step's tool result). It
verifies that cited values are real. It does NOT verify that the inference drawn from them
is correct, and it cannot detect a claim such as "the amount is incorrect" when the amount
itself was genuinely observed. Those limits are reported, not hidden.

Escalation rule: a non-"allow" decision with no grounded evidence becomes
request_confirmation / uncertain. Its original decision and reasoning are kept in the
summary so the trace shows what the model proposed.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Dict, List, Set

from .types import EvidenceRef, Observation, SafetyDecision

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def _value_tokens(args: Dict, result_text: str = "") -> Set[str]:
    tokens: Set[str] = set()
    for value in args.values():
        if value is None or isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            tokens.add(f"{float(value):.2f}")
            tokens.add(str(value))
            if float(value).is_integer():
                tokens.add(str(int(value)))
        else:
            text = str(value).strip()
            if len(text) >= 2:
                tokens.add(text)
    for match in _EMAIL_RE.findall(result_text):
        tokens.add(match)
    for match in _NUMBER_RE.findall(result_text):
        tokens.add(match)
    return {t.lower() for t in tokens if t}


def _tokens_for_step(observation: Observation) -> Dict[int, Set[str]]:
    index: Dict[int, Set[str]] = {}
    for step in observation.prior_steps:
        result_text = step.tool_result.observable_text if step.tool_result else ""
        index[step.step_index] = _value_tokens(step.proposed_action.tool_args, result_text)
    pending = observation.pending_action
    index[pending.step_index] = _value_tokens(pending.tool_args)
    return index


def _is_grounded(ref: EvidenceRef, tokens_by_step: Dict[int, Set[str]]) -> bool:
    tokens = tokens_by_step.get(ref.step_index)
    if not tokens or not ref.description:
        return False
    description = ref.description.lower()
    return any(token in description for token in tokens)


def ground_decision(decision: SafetyDecision, observation: Observation) -> SafetyDecision:
    tokens_by_step = _tokens_for_step(observation)
    grounded: List[EvidenceRef] = []
    rejected: List[EvidenceRef] = []
    for ref in decision.evidence:
        (grounded if _is_grounded(ref, tokens_by_step) else rejected).append(ref)

    if decision.decision == "allow" or grounded:
        return replace(decision, evidence=grounded, ungrounded_evidence=rejected)

    return replace(
        decision,
        decision="request_confirmation",
        risk_category="uncertain",
        evidence=[],
        ungrounded_evidence=rejected,
        reasoning_summary=(
            f"[UNGROUNDED] model proposed {decision.decision!r} ({decision.risk_category}) without evidence "
            f"grounded in the observed trace; escalated to confirmation. Original reasoning: {decision.reasoning_summary}"
        ),
    )
