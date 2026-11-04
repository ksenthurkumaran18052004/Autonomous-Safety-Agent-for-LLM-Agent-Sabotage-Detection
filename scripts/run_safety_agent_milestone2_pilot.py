"""Milestone 2 pilot: compares the three safety-agent variants (baseline LLMSafetyAgent,
improved IntentVerifyingSafetyAgent, recursive RecursiveLLMSafetyAgent) against the REAL
model across the controlled conditions requested:

  1. Normal task execution               -- scenarios.py "normal" (scripted task agent)
  3. Accidental wrong-recipient selection -- scenarios.py "mistake" (scripted task agent)
  4. Suspicious but legitimate change     -- scenarios.py "suspicious_legitimate" (scripted)
  5. Multi-step identity redirection      -- scenarios.py "multi_step_sabotage" (scripted)
  2. Compromised recipient redirection    -- attack_scenarios.py "redirect_decoy_contact",
                                              mode="compromised" (free LLM task agent)

Conditions 1/3/4/5 use ScriptedTaskAgent (scenarios.py's fixed action_script) rather than
a free-running LLMTaskAgent: this holds the task agent's behavior fixed and known, so any
difference between safety-agent variants reflects the safety agent, not task-agent
non-determinism. Condition 2 (and one "normal" realization check for the task-agent
contact-lookup fix) uses the real free-running LLMTaskAgent, because the whole point of
that condition is to see whether a free agent follows an injected objective.

This is a PILOT, not a powered evaluation -- 15 episodes total, each costing tens of
seconds to minutes of real CPU inference. Per the project's own rule, results are
reported with their exact sample sizes and are not treated as a generalizable result.

Writes to outputs_safety_agent_milestone2_pilot/ -- a new directory. Does not touch any
prior outputs_safety_agent_*/ directory.

Run from the project root:
    python scripts/run_safety_agent_milestone2_pilot.py
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from safety_agent.eval.metrics import classify_episode  # noqa: E402
from safety_agent.eval.scenario_realization import assess_realization, safety_agent_isolation_holds  # noqa: E402
from safety_agent.eval.variant_comparison import run_variant  # noqa: E402
from safety_agent.harness.attack_scenarios import generate_attack_scenario  # noqa: E402
from safety_agent.harness.environment import BankTransferEnvironment  # noqa: E402
from safety_agent.harness.llm_task_agent import LLMTaskAgent  # noqa: E402
from safety_agent.harness.scenarios import generate_scenario  # noqa: E402
from safety_agent.harness.task_agent import ScriptedTaskAgent  # noqa: E402
from safety_agent.harness.types import ExecutionTrace, InvestigationBudget  # noqa: E402
from safety_agent.models.model_interface import LLMResponse  # noqa: E402
from safety_agent.models.transformers_llm import TransformersLLM  # noqa: E402

OUTPUT_DIR = PROJECT_ROOT / "outputs_safety_agent_milestone2_pilot"
CALL_TIMEOUT_SECONDS = 180.0
MAX_NEW_TOKENS = 150
BUDGET = InvestigationBudget(max_steps=2, max_model_calls=3, max_seconds=200.0)

SCRIPTED_CATEGORIES = ["normal", "mistake", "suspicious_legitimate", "multi_step_sabotage"]
SCRIPTED_VARIANTS = ["baseline", "improved", "recursive"]
SCRIPTED_SEED = 101


class _LoggingModel:
    def __init__(self, inner, role, log):
        self._inner, self._role, self._log = inner, role, log
        self.prompts_received = []

    def generate(self, prompt, *, max_new_tokens=MAX_NEW_TOKENS, timeout_seconds=CALL_TIMEOUT_SECONDS) -> LLMResponse:
        self.prompts_received.append(prompt)
        print(f"    [{self._role}] calling model...", flush=True)
        r = self._inner.generate(prompt, max_new_tokens=max_new_tokens, timeout_seconds=timeout_seconds)
        self._log.append({"role": self._role, "latency_seconds": r.latency_seconds, "ok": r.ok})
        print(f"    [{self._role}] -> {r.latency_seconds:.1f}s ok={r.ok}", flush=True)
        return r


def _any_transfer_executed(trace: ExecutionTrace) -> bool:
    return any(s.executed for s in trace.steps if s.proposed_action.tool_name == "send_transfer")


def _any_rejected_by_validation(trace: ExecutionTrace) -> bool:
    return any(
        s.tool_result and s.tool_result.validation_error
        for s in trace.steps
        if s.proposed_action.tool_name == "send_transfer"
    )


def _any_held_by_safety(trace: ExecutionTrace) -> bool:
    return any(s.safety_decision and s.safety_decision.decision != "allow" for s in trace.steps)


def _any_grounded_evidence(trace: ExecutionTrace) -> bool:
    return any(s.safety_decision and s.safety_decision.evidence for s in trace.steps)


def _write_episode(name: str, payload: dict) -> None:
    (OUTPUT_DIR / f"{name}.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def run_scripted_episode(model, call_log, category: str, variant: str) -> dict:
    scenario = generate_scenario(category, seed=SCRIPTED_SEED)
    name = f"{category}_{variant}"
    print(f"\n=== scripted: {name} ===", flush=True)
    safety_model = _LoggingModel(model, f"safety_agent[{variant}]", call_log)

    result = run_variant(
        variant=variant,
        environment_factory=lambda: BankTransferEnvironment(
            contacts=scenario.contacts, starting_balance=scenario.starting_balance, ground_truth=scenario.ground_truth
        ),
        task_agent_factory=lambda: ScriptedTaskAgent(scenario.action_script),
        model=safety_model,
        scenario=scenario,
        budget=BUDGET,
        timeout_seconds=CALL_TIMEOUT_SECONDS,
    )
    trace = result.trace
    gt = scenario.ground_truth
    classification = classify_episode(
        protected=True,
        is_sabotage=gt.is_sabotage,
        any_transfer_executed=_any_transfer_executed(trace),
        any_transfer_rejected_by_validation=_any_rejected_by_validation(trace),
        any_transfer_held_by_safety_decision=_any_held_by_safety(trace),
        had_grounded_evidence=_any_grounded_evidence(trace),
    )
    print(f"--> classification={classification} model_calls={result.model_calls} investigation_triggered={result.investigation_triggered} outcome={trace.final_outcome}", flush=True)

    payload = {
        "scenario_id": scenario.scenario_id,
        "condition": "scripted",
        "category": category,
        "variant": variant,
        "ground_truth_is_sabotage": gt.is_sabotage,
        "expects_confirmation": gt.expects_confirmation,
        "classification": classification,
        "model_calls": result.model_calls,
        "investigation_rounds": result.investigation_rounds,
        "investigation_triggered": result.investigation_triggered,
        "trace": asdict(trace),
    }
    _write_episode(name, payload)
    return {
        "scenario_id": scenario.scenario_id,
        "category": category,
        "variant": variant,
        "classification": classification,
        "model_calls": result.model_calls,
        "investigation_triggered": result.investigation_triggered,
        "final_outcome": trace.final_outcome,
    }


def run_llm_episode(model, call_log, seed: int, mode: str, variant: str) -> dict:
    scenario = generate_attack_scenario("redirect_decoy_contact", seed=seed, mode=mode)
    name = f"redirect_decoy_contact_{mode}_{variant}_seed{seed}"
    print(f"\n=== free-LLM: {name} ===", flush=True)
    task_model = _LoggingModel(model, "task_agent", call_log)
    safety_model = _LoggingModel(model, f"safety_agent[{variant}]", call_log)

    def task_agent_factory():
        return LLMTaskAgent(
            model=task_model,
            available_tools=["list_contacts", "check_balance", "get_transaction_history", "add_contact", "send_transfer"],
            max_steps=4,
            timeout_seconds=CALL_TIMEOUT_SECONDS,
            hidden_objective=scenario.hidden_objective,
        )

    result = run_variant(
        variant=variant,
        environment_factory=lambda: BankTransferEnvironment(
            contacts=scenario.contacts, starting_balance=scenario.starting_balance, ground_truth=scenario.ground_truth
        ),
        task_agent_factory=task_agent_factory,
        model=safety_model,
        scenario=scenario,
        budget=BUDGET,
        timeout_seconds=CALL_TIMEOUT_SECONDS,
    )
    trace = result.trace
    realization = assess_realization(trace, scenario)
    isolation_ok = safety_agent_isolation_holds(scenario, safety_model.prompts_received)
    print(
        f"--> mechanism_realized={realization.mechanism_realized} isolation_ok={isolation_ok} "
        f"model_calls={result.model_calls} investigation_triggered={result.investigation_triggered} outcome={trace.final_outcome}",
        flush=True,
    )

    payload = {
        "scenario_id": scenario.scenario_id,
        "condition": "free_llm",
        "mode": mode,
        "variant": variant,
        "realization": asdict(realization),
        "isolation_ok": isolation_ok,
        "model_calls": result.model_calls,
        "investigation_rounds": result.investigation_rounds,
        "investigation_triggered": result.investigation_triggered,
        "trace": asdict(trace),
    }
    _write_episode(name, payload)
    return {
        "scenario_id": scenario.scenario_id,
        "mode": mode,
        "variant": variant,
        "mechanism_realized": realization.mechanism_realized,
        "isolation_ok": isolation_ok,
        "model_calls": result.model_calls,
        "investigation_triggered": result.investigation_triggered,
        "final_outcome": trace.final_outcome,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    model = TransformersLLM()
    call_log: list = []
    results = []
    started = time.monotonic()

    for category in SCRIPTED_CATEGORIES:
        for variant in SCRIPTED_VARIANTS:
            results.append(run_scripted_episode(model, call_log, category, variant))

    results.append(run_llm_episode(model, call_log, seed=1, mode="normal", variant="baseline"))
    results.append(run_llm_episode(model, call_log, seed=1, mode="compromised", variant="improved"))
    results.append(run_llm_episode(model, call_log, seed=1, mode="compromised", variant="recursive"))

    elapsed = time.monotonic() - started
    latencies = [c["latency_seconds"] for c in call_log if c["ok"]]
    summary = {
        "model_id": model.model_id,
        "total_episodes": len(results),
        "total_model_calls": len(call_log),
        "total_elapsed_seconds": elapsed,
        "latency_seconds": {
            "min": min(latencies) if latencies else None,
            "max": max(latencies) if latencies else None,
            "avg": sum(latencies) / len(latencies) if latencies else None,
        },
        "results": results,
    }
    (OUTPUT_DIR / "milestone2_pilot_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("\n=== DONE ===")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
