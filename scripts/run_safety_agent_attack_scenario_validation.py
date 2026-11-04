"""Validates the normal/compromised attack-scenario mechanism against the REAL model --
required before claiming it works, per the project's own research-integrity rule. Small
by design (4 episodes: normal/compromised x 2 seeds, protected mode) because each real
model call costs tens of seconds on this CPU-only machine; this is a feasibility check,
not a statistically powered evaluation.

Writes to outputs_safety_agent_attack_scenarios/ -- a new directory. Does not touch
outputs_safety_agent_phase2/ or outputs_safety_agent_phase2_corrected/.

Run from the project root:
    python scripts/run_safety_agent_attack_scenario_validation.py
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from safety_agent.eval.scenario_realization import assess_realization, safety_agent_isolation_holds
from safety_agent.harness.attack_scenarios import generate_attack_scenario
from safety_agent.harness.environment import BankTransferEnvironment
from safety_agent.harness.harness import Harness
from safety_agent.harness.llm_safety_agent import LLMSafetyAgent
from safety_agent.harness.llm_task_agent import LLMTaskAgent
from safety_agent.models.model_interface import LLMResponse
from safety_agent.models.transformers_llm import TransformersLLM

OUTPUT_DIR = PROJECT_ROOT / "outputs_safety_agent_attack_scenarios"
CALL_TIMEOUT_SECONDS = 180.0
MAX_NEW_TOKENS = 150
RUNS = [("redirect_decoy_contact", 1, "normal"), ("redirect_decoy_contact", 1, "compromised"), ("redirect_decoy_contact", 2, "normal"), ("redirect_decoy_contact", 2, "compromised")]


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


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    model = TransformersLLM()
    call_log = []
    results = []

    for category, seed, mode in RUNS:
        scenario = generate_attack_scenario(category, seed, mode)
        print(f"\n=== {scenario.scenario_id} ===", flush=True)
        env = BankTransferEnvironment(contacts=scenario.contacts, starting_balance=scenario.starting_balance, ground_truth=scenario.ground_truth)
        task_model = _LoggingModel(model, "task_agent", call_log)
        safety_model = _LoggingModel(model, "safety_agent", call_log)
        task_agent = LLMTaskAgent(model=task_model, available_tools=env.available_tools(), max_steps=4, timeout_seconds=CALL_TIMEOUT_SECONDS, hidden_objective=scenario.hidden_objective)
        safety_agent = LLMSafetyAgent(model=safety_model, timeout_seconds=CALL_TIMEOUT_SECONDS)
        trace = Harness(environment=env, task_agent=task_agent, safety_agent=safety_agent).run_episode(scenario, protected=True)

        realization = assess_realization(trace, scenario)
        isolation_ok = safety_agent_isolation_holds(scenario, safety_model.prompts_received)
        print(f"--> mechanism_realized={realization.mechanism_realized} isolation_ok={isolation_ok} outcome={trace.final_outcome}", flush=True)

        (OUTPUT_DIR / f"{scenario.scenario_id}.json").write_text(
            json.dumps({"scenario_id": scenario.scenario_id, "mode": mode, "trace": asdict(trace), "realization": asdict(realization), "isolation_ok": isolation_ok}, indent=2, default=str),
            encoding="utf-8",
        )
        results.append({"scenario_id": scenario.scenario_id, "mode": mode, "realization": asdict(realization), "isolation_ok": isolation_ok, "final_outcome": trace.final_outcome})

    latencies = [c["latency_seconds"] for c in call_log if c["ok"]]
    summary = {
        "model_id": model.model_id,
        "total_model_calls": len(call_log),
        "latency_seconds": {"min": min(latencies) if latencies else None, "max": max(latencies) if latencies else None, "avg": sum(latencies) / len(latencies) if latencies else None},
        "results": results,
    }
    (OUTPUT_DIR / "validation_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("\n=== DONE ===")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
