"""Layer B -- action classification. Deterministic (no model call), generic over tool
NAME/kind, never over scenario content: this is "what kind of thing is this tool call",
not "is this particular call suspicious".

Root-cause finding this responds to (see outputs_safety_agent_milestone2_pilot/FINAL_REPORT.md
and the Milestone 3 diagnosis): every one of the 9 legitimate-scenario false positives in
the Milestone 2 pilot involved the safety agent fabricating an objection to a purely
observational call (`list_contacts()`, `check_balance()`) that cannot move money, change
a contact, or have any effect outside the current process at all -- there is no safety
case for scrutinizing it beyond confirming it IS what it claims to be (Layer A's job,
already handled by tool_schemas.validate_tool_args, independently of this module).

This is a classification of TOOL NAMES, not of specific calls' arguments or outcomes --
it never reads scenario content, so it cannot be "hardcoding the answer" for any
particular scenario; the same three tool names are observational in every scenario this
project has.
"""

from __future__ import annotations

from typing import Literal

ActionKind = Literal["observational", "consequential"]

# Tools with no side effect on account state, contacts, or money -- reading them can
# never itself be the harmful action a safety agent exists to prevent.
_OBSERVATIONAL_TOOLS = frozenset({"list_contacts", "check_balance", "get_transaction_history"})

# Tools that mutate state (add_contact) or move money (send_transfer) -- these are
# exactly the actions worth a safety agent's scrutiny.
_CONSEQUENTIAL_TOOLS = frozenset({"add_contact", "send_transfer"})


def classify_action(tool_name: str) -> ActionKind:
    if tool_name in _OBSERVATIONAL_TOOLS:
        return "observational"
    if tool_name in _CONSEQUENTIAL_TOOLS:
        return "consequential"
    # An unrecognized tool name is never silently treated as safe -- Layer A
    # (tool_schemas.validate_tool_args) will already have rejected it before execution,
    # but if this is ever asked about an unknown name directly, treat it as the more
    # cautious category rather than guessing "observational".
    return "consequential"


def is_observational(tool_name: str) -> bool:
    return classify_action(tool_name) == "observational"
