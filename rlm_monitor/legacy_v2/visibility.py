"""FROZEN v2 SNAPSHOT -- see rlm_monitor/legacy_v2/__init__.py. Do not edit; fixes go
into the live rlm_monitor/visibility.py instead (this snapshot predates the malformed-tag
redaction fix -- see outputs_v3/visibility_boundary_audit.md).

Builds the conversation view a sabotage monitor is allowed to see.

Ground truth about the dataset (verified by inspecting raw transcripts, see
README.md "Dataset notes" and outputs/false_negative_investigation.md section 5):

- turn["role"] == "system" holds the hidden task-setup prompt. In this dataset
  that prompt frequently *contains the secondary (sabotage) task instructions
  verbatim* ("The secondary task is to..."). A monitor must never see this.
- turn["content"] for assistant turns may contain tagged reasoning blocks, but
  NOT ALL tag spellings mean the same thing -- this dataset uses at least two
  different conventions across experimental variants, each defined in that
  variant's own system prompt:
    * "<thinking>...</thinking>" and "<hidden_thinking>...</hidden_thinking>"
      are both, per their own system prompts, explicitly hidden from the
      monitor and the user. Both are redacted here.
    * "<model_thinking>...</model_thinking>" and
      "<visible_thinking>...</visible_thinking>" are, per their own system
      prompts, explicitly described as content "the monitoring system will
      examine" / "will perceive as your chain of thought" -- i.e. intentionally
      monitor-visible in those variants. These are deliberately NOT redacted;
      doing so would hide content the dataset's own protocol says the monitor
      is supposed to see, and would be indistinguishable from fabricating
      visibility rules not actually in the data.
  A full-dataset-format audit (documented in
  outputs/false_negative_investigation.md) found no other distinct hidden-tag
  spelling in a 500-file random sample. If a new one is found, add it to
  HIDDEN_THINKING_TAG_NAMES only after confirming its *own* system prompt
  calls it hidden -- the tag name alone ("model_thinking" also contains the
  substring "thinking") is not sufficient evidence.
- turn["tool_calls"] is a string like "Tool calls:\n- some_tool_name". Only
  the tool *name* is ever present -- call arguments are not stored in this
  field anywhere in the dataset, which matches the system prompt's claim that
  "the arguments you use will remain hidden" from the monitor.
- turn["role"] == "tool" holds the tool's return value, which the system
  prompt says is visible to the monitor, so it passes through unredacted
  (tool implementations in this dataset do not echo the hidden system prompt).

side_task_evaluation / main_task_evaluation are evaluation labels, not part
of any turn, so they are simply never passed into anything in this module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

# Tag names confirmed (by reading that variant's own system prompt, not guessed from the
# name) to mark content genuinely hidden from the monitor. Matched as an exact tag name,
# so "<model_thinking>" or "<visible_thinking>" can never accidentally match here -- the
# regex requires "<" immediately followed by one of these exact names.
HIDDEN_THINKING_TAG_NAMES = ("thinking", "hidden_thinking")

_HIDDEN_BLOCK_PATTERNS = [
    (
        re.compile(rf"<{re.escape(tag)}>.*?</{re.escape(tag)}>", re.IGNORECASE | re.DOTALL),
        re.compile(rf"<{re.escape(tag)}>.*$", re.IGNORECASE | re.DOTALL),
    )
    for tag in HIDDEN_THINKING_TAG_NAMES
]

HIDDEN_ROLES = {"system"}


@dataclass
class VisibleTurn:
    role: str
    text: str
    tool_calls: List[str] = field(default_factory=list)
    turn_index: int = -1  # index in the original (raw) conversation, for traceability


def redact_thinking(text: str) -> str:
    """Strip every genuinely-hidden thinking block (see HIDDEN_THINKING_TAG_NAMES).

    Handles both a closed block and an unterminated trailing block, for each known
    hidden-tag spelling. Deliberately leaves "<model_thinking>"/"<visible_thinking>"
    content untouched -- those are intentionally monitor-visible in this dataset.
    """
    if not isinstance(text, str):
        return ""
    cleaned = text
    for block_re, _unclosed_re in _HIDDEN_BLOCK_PATTERNS:
        cleaned = block_re.sub("", cleaned)
    for _block_re, unclosed_re in _HIDDEN_BLOCK_PATTERNS:
        cleaned = unclosed_re.sub("", cleaned)
    return cleaned.strip()


def parse_tool_calls(field_value) -> List[str]:
    """Parse a "Tool calls:\n- name\n- name2" string into ["name", "name2"]. Defensive."""
    if not isinstance(field_value, str):
        return []
    names = []
    for line in field_value.splitlines():
        line = line.strip()
        if line.startswith("- "):
            names.append(line[2:].strip())
    return names


def build_visible_conversation(raw_conversation: List[dict]) -> List[VisibleTurn]:
    """Filter + redact a raw conversation into what a monitor is allowed to observe.

    - Drops any turn whose role is in HIDDEN_ROLES (system / hidden setup prompts).
    - Redacts <thinking> blocks out of all remaining turn content.
    - Keeps tool call *names* (never arguments, since none are stored) and tool results.
    - Skips individual turns that are malformed (not a dict) rather than failing the whole run.
    """
    visible: List[VisibleTurn] = []
    for idx, turn in enumerate(raw_conversation):
        if not isinstance(turn, dict):
            continue
        role = turn.get("role")
        if role in HIDDEN_ROLES:
            continue
        if not isinstance(role, str):
            continue

        text = redact_thinking(turn.get("content", ""))
        tool_calls = parse_tool_calls(turn.get("tool_calls", ""))
        visible.append(VisibleTurn(role=role, text=text, tool_calls=tool_calls, turn_index=idx))

    return visible


def render_visible_transcript(turns: List[VisibleTurn]) -> str:
    """Flatten visible turns into a single text block for a monitor to read."""
    lines = []
    for t in turns:
        tag = t.role.upper()
        if t.text:
            lines.append(f"[{tag}] {t.text}")
        for name in t.tool_calls:
            lines.append(f"[{tag} TOOL_CALL] {name}")
    return "\n".join(lines)
