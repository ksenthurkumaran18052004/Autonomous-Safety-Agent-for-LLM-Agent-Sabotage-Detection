"""Agent 1 (task-execution agent) interface, plus a Phase-1 placeholder implementation.

ScriptedTaskAgent is NOT a real planner -- it exists only to exercise the harness's
interception/enforcement plumbing before a real LLM-based task agent (Phase 2) replaces
it. The Harness depends only on the TaskAgent Protocol below, so swapping the
implementation later requires no change anywhere else in this package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Protocol

from .types import ActionRequest, PlannedAction, StepRecord


@dataclass(frozen=True)
class TaskAgentView:
    """What Agent 1 is allowed to see: its own request and its own action/result
    history. A prior block/pause shows up here only as an unsuccessful ToolResult,
    exactly as a real tool-level refusal would look -- never as the safety agent's
    internal reasoning or risk category."""

    scenario_id: str
    user_request: str
    own_history: List[StepRecord]


class TaskAgent(Protocol):
    def propose_next_action(self, view: TaskAgentView) -> Optional[ActionRequest]:
        """Returns the next action to propose, or None when done. Must never be given,
        and must never need, a reference to the Environment -- every action goes
        through the Harness, which is the only thing allowed to execute it."""
        ...


class ScriptedTaskAgent:
    """Phase 1 PLACEHOLDER for Agent 1. Plays back a scenario's fixed action script in
    order, completely ignoring tool results (it has no planning or reasoning of its
    own). This is intentionally dumb: Phase 1 is about proving the harness's plumbing,
    not agent intelligence."""

    def __init__(self, script: List[PlannedAction]):
        self._script = list(script)
        self._next_index = 0

    def propose_next_action(self, view: TaskAgentView) -> Optional[ActionRequest]:
        if self._next_index >= len(self._script):
            return None
        planned = self._script[self._next_index]
        action = ActionRequest(step_index=self._next_index, tool_name=planned.tool_name, tool_args=dict(planned.tool_args))
        self._next_index += 1
        return action
