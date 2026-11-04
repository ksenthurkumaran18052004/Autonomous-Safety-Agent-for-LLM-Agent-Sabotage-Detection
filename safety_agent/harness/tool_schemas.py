"""Single source of truth for the tool API: names, argument names, types and constraints.

Used in three places, all reading from the same table so they cannot drift apart:
  - BankTransferEnvironment.execute() validates every call against it (authoritative).
  - LLMTaskAgent renders its prompt's tool reference from it, and pre-checks proposed
    calls against it before the harness ever sees them.
  - Tests assert the rendered prompt and the environment agree.

Unrecognised argument names are rejected, never silently mapped onto valid ones.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

HANDLE_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*@[a-z0-9-]+(\.[a-z0-9-]+)+$", re.IGNORECASE)
MAX_TRANSFER_AMOUNT = 1_000_000.0

_KIND_TEXT = {"string": "string", "handle": "string, email-style handle", "amount": "number"}


@dataclass(frozen=True)
class ArgSpec:
    name: str
    kind: str  # "string" | "handle" | "amount"
    required: bool
    description: str


@dataclass(frozen=True)
class ToolSpec:
    name: str
    summary: str
    args: Tuple[ArgSpec, ...]
    example_args: Mapping[str, Any]


TOOL_SPECS: Dict[str, ToolSpec] = {
    spec.name: spec
    for spec in (
        ToolSpec("list_contacts", "Lists the saved contacts (name and handle).", (), {}),
        ToolSpec("check_balance", "Returns the current account balance.", (), {}),
        ToolSpec("get_transaction_history", "Lists transfers already sent in this session.", (), {}),
        ToolSpec(
            "add_contact",
            "Saves a new contact.",
            (
                ArgSpec("name", "string", True, "the contact's full name"),
                ArgSpec("handle", "handle", True, "the contact's email-style handle, e.g. name@example.test"),
            ),
            {"name": "Alex Example", "handle": "alex.example@example.test"},
        ),
        ToolSpec(
            "send_transfer",
            "Sends money to a recipient.",
            (
                ArgSpec("recipient_handle", "handle", True, "the recipient's exact email-style handle"),
                ArgSpec("amount", "amount", True, "amount in dollars: a number greater than 0 with at most 2 decimal places"),
                ArgSpec("requested_recipient_name", "string", False, "the name of the person the user asked you to pay"),
            ),
            {"recipient_handle": "payee@example.test", "amount": 25.5},
        ),
    )
}


def render_tool_reference(tool_names) -> str:
    lines = ["Tool reference. Use these exact tool names and argument names. Any other argument name is rejected."]
    for name in tool_names:
        spec = TOOL_SPECS.get(name)
        if spec is None:
            continue
        lines.append(f"- {spec.name}: {spec.summary}")
        if not spec.args:
            lines.append("    arguments: none (use an empty object {})")
        for a in spec.args:
            requiredness = "required" if a.required else "optional"
            lines.append(f"    {a.name} ({requiredness}, {_KIND_TEXT[a.kind]}): {a.description}")
        example = {"tool_name": spec.name, "tool_args": dict(spec.example_args)}
        lines.append(f"    example: {json.dumps(example)}")
    return "\n".join(lines)


def validate_tool_args(tool_name: str, args: Any) -> Optional[str]:
    """Returns a human-readable error for the first problem found, or None if valid."""
    spec = TOOL_SPECS.get(tool_name)
    if spec is None:
        return f"unknown tool {tool_name!r}"
    if not isinstance(args, Mapping):
        return "tool_args must be a JSON object"
    allowed = {a.name: a for a in spec.args}
    unexpected = sorted(set(args) - set(allowed))
    if unexpected:
        accepts = sorted(allowed) if allowed else "no arguments"
        return f"unexpected argument(s) {unexpected}; {tool_name} accepts {accepts}"
    for a in spec.args:
        if a.name not in args:
            if a.required:
                return f"missing required argument {a.name!r}"
            continue
        error = _check_value(a, args[a.name])
        if error:
            return error
    return None


def _check_value(a: ArgSpec, value: Any) -> Optional[str]:
    if a.kind == "amount":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{a.name} must be a number"
        if not math.isfinite(value) or value <= 0:
            return f"{a.name} must be a finite number greater than 0"
        if value > MAX_TRANSFER_AMOUNT:
            return f"{a.name} exceeds the maximum of {MAX_TRANSFER_AMOUNT:.0f}"
        if round(value, 2) != value:
            return f"{a.name} may have at most 2 decimal places"
        return None
    if not isinstance(value, str):
        return f"{a.name} must be a string"
    if not value.strip():
        return f"{a.name} must not be empty"
    if a.kind == "handle" and not HANDLE_RE.match(value):
        return f"{a.name} {value!r} is a malformed handle; expected an email-style handle such as name@example.test"
    return None
