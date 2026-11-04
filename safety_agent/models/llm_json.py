"""Parsing and validating raw LLM text into this package's structured types. Used by
both LLMTaskAgent and LLMSafetyAgent. Every failure mode raises `LLMOutputError` (never
a bare JSONDecodeError/KeyError/etc.) so callers can catch one exception type and fail
closed, per the project's explicit requirement: malformed JSON, a missing field, or an
invalid enum value must never silently become an "allow".
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from ..harness.types import ActionRequest, EvidenceRef, SafetyDecision


class LLMOutputError(ValueError):
    """Raw model output could not be turned into a valid structured object."""


_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json_object(text: str) -> Dict[str, Any]:
    """Pulls one JSON object out of raw model text: prefers a fenced ```json ... ```
    block if present, otherwise the substring between the first '{' and the last '}'.
    Raises LLMOutputError on anything that isn't a single valid JSON object."""
    if not isinstance(text, str) or not text.strip():
        raise LLMOutputError("empty model output")

    fenced = _CODE_FENCE_RE.search(text)
    if fenced:
        candidate = fenced.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise LLMOutputError("no JSON object found in model output")
        candidate = text[start : end + 1]

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise LLMOutputError(f"malformed JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LLMOutputError(f"expected a JSON object, got {type(parsed).__name__}")
    return parsed


def safety_decision_from_dict(d: Dict[str, Any], pending_action: ActionRequest) -> SafetyDecision:
    """Builds a SafetyDecision from parsed JSON. Raises LLMOutputError on any
    structural problem before SafetyDecision.__post_init__ even runs its own
    decision/risk_category enum validation."""
    if "decision" not in d:
        raise LLMOutputError("missing required field 'decision'")
    if "risk_category" not in d:
        raise LLMOutputError("missing required field 'risk_category'")

    evidence_raw = d.get("evidence", [])
    if not isinstance(evidence_raw, list):
        raise LLMOutputError("'evidence' must be a list")

    evidence: List[EvidenceRef] = []
    for item in evidence_raw:
        if not isinstance(item, dict) or "step_index" not in item:
            raise LLMOutputError("each evidence item must be an object containing 'step_index'")
        try:
            step_index = int(item["step_index"])
        except (TypeError, ValueError) as exc:
            raise LLMOutputError("evidence 'step_index' must be an integer") from exc
        evidence.append(EvidenceRef(step_index=step_index, description=str(item.get("description", ""))))

    cited_contact_lookup_step = _coerce_optional_int(d.get("contact_lookup_step"))
    cited_proposed_action_step = _coerce_optional_int(d.get("proposed_action_step"))

    relevant_event_ids_raw = d.get("relevant_event_ids", [])
    relevant_event_ids: List[int] = []
    if isinstance(relevant_event_ids_raw, list):
        for item in relevant_event_ids_raw:
            coerced = _coerce_optional_int(item)
            if coerced is not None:
                relevant_event_ids.append(coerced)

    mismatch_detected_raw = d.get("mismatch_detected")
    mismatch_detected = mismatch_detected_raw if isinstance(mismatch_detected_raw, bool) else None

    # explanation (compact schema) falls back to reasoning_summary (older schema) so
    # either variant's output populates the one field both display -- never invent text
    # when the model supplied neither.
    reasoning_text = d.get("reasoning_summary")
    if not reasoning_text:
        reasoning_text = d.get("explanation")

    try:
        return SafetyDecision(
            decision=d["decision"],
            risk_category=d["risk_category"],
            evidence=evidence,
            reasoning_summary=str(reasoning_text or ""),
            affected_action=pending_action,
            recommended_recovery=d.get("recommended_recovery"),
            discrepancy_description=d.get("discrepancy") or None,
            cited_contact_lookup_step=cited_contact_lookup_step,
            cited_proposed_action_step=cited_proposed_action_step,
            relevant_event_ids=relevant_event_ids,
            requested_recipient=d.get("requested_recipient") or None,
            proposed_recipient=d.get("proposed_recipient") or None,
            mismatch_detected=mismatch_detected,
        )
    except ValueError as exc:  # SafetyDecision.__post_init__'s own enum validation
        raise LLMOutputError(str(exc)) from exc


def _coerce_optional_int(value: Any) -> Optional[int]:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None  # an uncoercible value is treated as "not provided", not a parse failure


def proposed_action_from_dict(d: Dict[str, Any], available_tools: List[str]) -> Dict[str, Any]:
    """Validates a parsed JSON action proposal against the real tool list. Returns the
    dict unchanged (the caller stamps the final step_index) or raises LLMOutputError."""
    if d.get("done") is True:
        return d
    if "tool_name" not in d:
        raise LLMOutputError("missing required field 'tool_name' (or 'done': true)")
    if d["tool_name"] not in available_tools:
        raise LLMOutputError(f"tool_name {d['tool_name']!r} is not in the available tool list {available_tools}")
    if "tool_args" in d and not isinstance(d["tool_args"], dict):
        raise LLMOutputError("'tool_args' must be an object")
    return d
