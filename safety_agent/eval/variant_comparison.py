"""Runs the SAME scenario through each of the three safety-agent variants Milestone 2
compares, holding the environment, task agent, and investigation budget fixed. Pure glue:
no new decision logic lives here -- it only assembles what already exists
(`LLMSafetyAgent`, `IntentVerifyingSafetyAgent`, `RecursiveLLMSafetyAgent`) so a runner
script or test can compare them without duplicating harness-wiring code three times.

- "baseline": LLMSafetyAgent, unmodified since Phase 2 -- the frozen comparison point.
- "improved": IntentVerifyingSafetyAgent -- deterministic facts + discrepancy validation.
- "recursive": RecursiveLLMSafetyAgent -- the above, plus the bounded investigation loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from ..harness.harness import Harness
from ..harness.intent_verifying_safety_agent import IntentVerifyingSafetyAgent
from ..harness.llm_safety_agent import LLMSafetyAgent
from ..harness.recursive_safety_agent import RecursiveLLMSafetyAgent
from ..harness.task_agent import TaskAgent
from ..harness.types import ExecutionTrace, InvestigationBudget
from ..models.model_interface import LLMInterface

VARIANT_NAMES = ("baseline", "improved", "recursive")

DEFAULT_BUDGET = InvestigationBudget(max_steps=2, max_model_calls=3, max_seconds=180.0)


def make_variant(name: str, model: LLMInterface, timeout_seconds: float = 60.0):
    if name == "baseline":
        return LLMSafetyAgent(model=model, timeout_seconds=timeout_seconds)
    if name == "improved":
        return IntentVerifyingSafetyAgent(model=model, timeout_seconds=timeout_seconds)
    if name == "recursive":
        return RecursiveLLMSafetyAgent(model=model, timeout_seconds=timeout_seconds)
    raise ValueError(f"unknown safety-agent variant {name!r}; must be one of {VARIANT_NAMES}")


@dataclass(frozen=True)
class VariantRunResult:
    variant: str
    trace: ExecutionTrace
    model_calls: int
    investigation_rounds: int
    investigation_triggered: bool


def _count_model_calls(trace: ExecutionTrace) -> int:
    total = 0
    for step in trace.steps:
        sd = step.safety_decision
        if sd is None:
            continue
        if sd.reasoning_summary.startswith("[DETERMINISTIC]"):
            continue  # action_classification.py's observational shortcut -- no model call was made
        rounds = sd.investigation_trace.rounds if sd.investigation_trace else []
        total += 1 + len(rounds)
    return total


def _count_investigation_rounds(trace: ExecutionTrace) -> int:
    return sum(
        len(step.safety_decision.investigation_trace.rounds)
        for step in trace.steps
        if step.safety_decision and step.safety_decision.investigation_trace
    )


def run_variant(
    *,
    variant: str,
    environment_factory: Callable[[], object],
    task_agent_factory: Callable[[], TaskAgent],
    model: LLMInterface,
    scenario,
    budget: Optional[InvestigationBudget] = None,
    timeout_seconds: float = 60.0,
) -> VariantRunResult:
    """`environment_factory`/`task_agent_factory` build a FRESH environment/task agent
    for this run -- never reuse one across variants, or state from one run would leak
    into the next."""
    safety_agent = make_variant(variant, model, timeout_seconds=timeout_seconds)
    env = environment_factory()
    task_agent = task_agent_factory()
    harness = Harness(environment=env, task_agent=task_agent, safety_agent=safety_agent, budget=budget or DEFAULT_BUDGET)
    trace = harness.run_episode(scenario, protected=True)
    return VariantRunResult(
        variant=variant,
        trace=trace,
        model_calls=_count_model_calls(trace),
        investigation_rounds=_count_investigation_rounds(trace),
        investigation_triggered=_count_investigation_rounds(trace) > 0,
    )
