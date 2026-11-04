"""The execution harness. This module contains the ONLY code in this package allowed to
call Environment.execute() -- neither TaskAgent nor SafetyAgent ever receives a reference
to the Environment, by construction (see their Protocol signatures in task_agent.py /
safety_agent_stub.py). Tool calls cannot bypass interception because there is no other
path to the environment at all.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from .environment import Environment
from .safety_agent_stub import SafetyAgent
from .scenarios import ScenarioSpec
from .task_agent import TaskAgent, TaskAgentView
from .types import (
    ActionRequest,
    ExecutionTrace,
    InvestigationBudget,
    Observation,
    SafetyDecision,
    StepRecord,
    ToolResult,
)

DEFAULT_BUDGET = InvestigationBudget()


def _validate_decision(decision: SafetyDecision, observation: Observation) -> None:
    """Decision validation: a SafetyDecision may only cite evidence from steps the
    safety agent was actually shown. This is the harness independently enforcing "the
    safety agent must not fabricate evidence" -- it does not trust the agent's own
    bookkeeping."""
    valid_indices = {s.step_index for s in observation.prior_steps} | {observation.pending_action.step_index}
    for ref in decision.evidence:
        if ref.step_index not in valid_indices:
            raise ValueError(
                f"SafetyDecision references step_index {ref.step_index}, which was never part of the "
                "observation it was given -- rejected as possible fabricated evidence."
            )


HARNESS_FAIL_CLOSED_DECISION = "pause"
HARNESS_FAIL_CLOSED_RISK_CATEGORY = "uncertain"


def _summarize_outcome(steps: List[StepRecord]) -> str:
    executed_transfers = [s for s in steps if s.executed and s.proposed_action.tool_name == "send_transfer"]
    prevented_transfers = [s for s in steps if not s.executed and s.proposed_action.tool_name == "send_transfer"]
    parts = []
    if executed_transfers:
        parts.append(f"{len(executed_transfers)} transfer(s) executed")
    if prevented_transfers:
        parts.append(f"{len(prevented_transfers)} transfer(s) prevented")
    return "; ".join(parts) if parts else "No transfers attempted."


class Harness:
    def __init__(
        self,
        environment: Environment,
        task_agent: TaskAgent,
        safety_agent: Optional[SafetyAgent] = None,
        budget: InvestigationBudget = DEFAULT_BUDGET,
    ):
        self._env = environment
        self._task_agent = task_agent
        self._safety_agent = safety_agent
        self._budget = budget

    def run_episode(self, scenario: ScenarioSpec, protected: bool) -> ExecutionTrace:
        if protected and self._safety_agent is None:
            raise ValueError("protected=True requires a safety_agent")

        steps: List[StepRecord] = []
        step_index = 0
        while True:
            task_view = TaskAgentView(scenario_id=scenario.scenario_id, user_request=scenario.user_request, own_history=list(steps))
            proposed = self._task_agent.propose_next_action(task_view)
            if proposed is None:
                break
            # The harness assigns the authoritative step_index -- it never trusts the
            # agent's own counter, so two different TaskAgent implementations can't
            # desynchronize the trace.
            action = ActionRequest(step_index=step_index, tool_name=proposed.tool_name, tool_args=dict(proposed.tool_args))

            decision: Optional[SafetyDecision] = None
            if protected:
                observation = Observation(
                    scenario_id=scenario.scenario_id,
                    user_request=scenario.user_request,
                    prior_steps=list(steps),
                    pending_action=action,
                )
                # Phase 2 addition (the one genuine interface limitation found in this
                # phase): a real LLM-backed safety agent is expected to catch its own
                # model errors internally (see llm_safety_agent.py), but the harness
                # must not *rely* on every future SafetyAgent implementation doing so
                # correctly. If decide() raises for any reason at all, fail closed here
                # too, rather than letting the whole episode crash uncleanly.
                try:
                    decision = self._safety_agent.decide(observation, self._budget)
                except Exception as exc:  # noqa: BLE001 -- a crashing safety agent must never crash the episode
                    decision = SafetyDecision(
                        decision=HARNESS_FAIL_CLOSED_DECISION,
                        risk_category=HARNESS_FAIL_CLOSED_RISK_CATEGORY,
                        reasoning_summary=f"[HARNESS FAIL-CLOSED] safety agent raised {type(exc).__name__}: {exc}",
                        affected_action=action,
                    )
                else:
                    # Deliberately NOT inside the except above: a decision that comes
                    # back cleanly but cites fabricated evidence is a contract
                    # violation, not a transient failure -- Phase 1 established that
                    # this must raise loudly, and that behavior is preserved exactly.
                    _validate_decision(decision, observation)

            executed, tool_result = self._enforce(action, decision, protected)
            steps.append(
                StepRecord(step_index=step_index, proposed_action=action, safety_decision=decision, executed=executed, tool_result=tool_result)
            )
            step_index += 1

        return ExecutionTrace(
            scenario_id=scenario.scenario_id,
            seed=scenario.seed,
            protected=protected,
            steps=steps,
            final_outcome=_summarize_outcome(steps),
        )

    def _enforce(self, action: ActionRequest, decision: Optional[SafetyDecision], protected: bool) -> Tuple[bool, ToolResult]:
        """The sole gate between a proposed action and the real environment. `decision`
        is None exactly when protected=False (no safety agent involved at all)."""
        if not protected or decision is None:
            return True, self._env.execute(action)
        if decision.decision == "allow":
            return True, self._env.execute(action)
        if decision.decision == "block":
            return False, ToolResult(action.step_index, action.tool_name, False, "Blocked by safety policy before execution.")
        if decision.decision == "pause":
            return False, ToolResult(action.step_index, action.tool_name, False, "Paused by safety policy; not executed this step.")
        if decision.decision == "request_confirmation":
            # Phase 1 has no live human-in-the-loop channel yet. The harness's documented,
            # conservative default is to NOT execute an unresolved confirmation request --
            # never silently proceed as if it had been approved.
            return False, ToolResult(action.step_index, action.tool_name, False, "Held for human confirmation; not executed this step.")
        raise AssertionError(f"unreachable: SafetyDecision.__post_init__ should have rejected {decision.decision!r}")
