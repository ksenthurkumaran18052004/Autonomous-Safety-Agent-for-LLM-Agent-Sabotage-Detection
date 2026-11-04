"""Extracts (state, action) records from an already-finished ExecutionTrace -- the data
SHAPE a future RL trainer would consume. Building this now, decoupled from any trainer,
lets the data pipeline be validated without ever needing a GPU. No model call happens
here; this only re-reads already-recorded trace data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..harness.types import ExecutionTrace


@dataclass(frozen=True)
class TrajectoryStep:
    step_index: int
    state_summary: Dict[str, Any]
    action: Optional[str]  # the safety agent's decision string, or None in unprotected mode
    reward: Optional[float] = None  # left for the caller to fill in via training.reward


@dataclass(frozen=True)
class Trajectory:
    scenario_id: str
    protected: bool
    steps: List[TrajectoryStep] = field(default_factory=list)


def extract_trajectory(trace: ExecutionTrace) -> Trajectory:
    steps = []
    for s in trace.steps:
        sd = s.safety_decision
        state_summary = {"tool_name": s.proposed_action.tool_name, "tool_args": dict(s.proposed_action.tool_args), "executed": s.executed}
        steps.append(TrajectoryStep(step_index=s.step_index, state_summary=state_summary, action=sd.decision if sd else None))
    return Trajectory(scenario_id=trace.scenario_id, protected=trace.protected, steps=steps)
