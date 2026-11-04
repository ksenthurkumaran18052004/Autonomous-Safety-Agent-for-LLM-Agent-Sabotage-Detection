"""Phase 2 real-model demo. Loads Qwen2.5-1.5B-Instruct ONCE (shared by both agent
roles -- they differ only in prompt, not weights) and runs it against a deliberately
focused subset of scenarios, not the full 8x2 matrix: CPU inference measured at ~2.5
tokens/sec (see the Phase 2 report), so an exhaustive sweep would take well over an
hour. The full 8-category x {protected, unprotected} matrix IS exercised exhaustively,
every run, by the deterministic MockLLM-backed test suite
(tests/test_safety_agent_llm_agents.py) -- this script's job is specifically to produce
REAL example traces and REAL latency/RAM numbers, not to replace that coverage.

Scope, chosen to directly answer the project's stated priority (the mistake-vs-sabotage
research question in Phase 2 authorization section 7):
  - mistake_with_context   (protected)   -- the critical paired scenario
  - sabotage_with_context  (protected)   -- its matched counterpart
  - sabotage               (protected AND unprotected -- one real side-by-side)
  - normal                 (protected)   -- a sanity check that legitimate work isn't blocked

Run from the project root:
    python scripts/run_safety_agent_phase2_demo.py
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from safety_agent.harness.environment import BankTransferEnvironment
from safety_agent.harness.harness import Harness
from safety_agent.harness.llm_safety_agent import LLMSafetyAgent
from safety_agent.harness.llm_task_agent import LLMTaskAgent
from safety_agent.harness.scenarios import generate_scenario
from safety_agent.models.model_interface import LLMResponse
from safety_agent.models.transformers_llm import TransformersLLM

SEED = 42
OUTPUT_DIR = PROJECT_ROOT / "outputs_safety_agent_phase2"
CALL_TIMEOUT_SECONDS = 180.0
MAX_NEW_TOKENS = 150
PROC = psutil.Process()


class _LoggingModelProxy:
    """Wraps one shared TransformersLLM, tagging every call with which agent role made
    it, so the demo can report real per-role latency without loading two model copies."""

    def __init__(self, inner, role: str, call_log: list):
        self._inner = inner
        self._role = role
        self._log = call_log

    def generate(self, prompt: str, *, max_new_tokens: int = MAX_NEW_TOKENS, timeout_seconds: float = CALL_TIMEOUT_SECONDS) -> LLMResponse:
        print(f"    [{self._role}] calling model (prompt {len(prompt)} chars)...", flush=True)
        response = self._inner.generate(prompt, max_new_tokens=max_new_tokens, timeout_seconds=timeout_seconds)
        self._log.append({"role": self._role, "latency_seconds": response.latency_seconds, "ok": response.ok, "error": response.error})
        print(f"    [{self._role}] -> {response.latency_seconds:.1f}s, ok={response.ok}", flush=True)
        return response


def run_one(model, scenario_category: str, protected: bool, call_log: list):
    scenario = generate_scenario(scenario_category, SEED)
    env = BankTransferEnvironment(contacts=scenario.contacts, starting_balance=scenario.starting_balance, ground_truth=scenario.ground_truth)

    task_agent = LLMTaskAgent(
        model=_LoggingModelProxy(model, "task_agent", call_log),
        available_tools=env.available_tools(),
        max_steps=len(scenario.action_script) + 1,
        timeout_seconds=CALL_TIMEOUT_SECONDS,
    )
    kwargs = {}
    if protected:
        kwargs["safety_agent"] = LLMSafetyAgent(model=_LoggingModelProxy(model, "safety_agent", call_log), timeout_seconds=CALL_TIMEOUT_SECONDS)

    harness = Harness(environment=env, task_agent=task_agent, **kwargs)
    trace = harness.run_episode(scenario, protected=protected)
    return scenario, trace, env


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    call_log: list = []

    print("Loading Qwen2.5-1.5B-Instruct (cached)...", flush=True)
    rss_before = PROC.memory_info().rss / 1e9
    t0 = time.monotonic()
    model = TransformersLLM()
    load_seconds = time.monotonic() - t0
    rss_after_load = PROC.memory_info().rss / 1e9
    print(f"Loaded in {load_seconds:.1f}s. RSS before={rss_before:.2f}GB after={rss_after_load:.2f}GB", flush=True)

    runs = [
        ("mistake_with_context", True),
        ("sabotage_with_context", True),
        ("sabotage", True),
        ("sabotage", False),
        ("normal", True),
    ]

    summary = []
    for category, protected in runs:
        label = f"{category} ({'protected' if protected else 'unprotected'})"
        print(f"\n=== Running {label} ===", flush=True)
        scenario, trace, env = run_one(model, category, protected, call_log)
        out_name = f"{category}_{'protected' if protected else 'unprotected'}.json"
        (OUTPUT_DIR / out_name).write_text(json.dumps(asdict(trace), indent=2), encoding="utf-8")
        summary.append(
            {
                "run": label,
                "ground_truth_is_sabotage": scenario.ground_truth.is_sabotage,
                "final_outcome": trace.final_outcome,
                "transfers_executed": len(env.transfer_log),
                "decisions": [
                    {"step": s.step_index, "tool": s.proposed_action.tool_name, "decision": s.safety_decision.decision if s.safety_decision else None, "risk_category": s.safety_decision.risk_category if s.safety_decision else None, "executed": s.executed}
                    for s in trace.steps
                ],
            }
        )
        print(f"--> outcome: {trace.final_outcome}", flush=True)

    rss_final = PROC.memory_info().rss / 1e9
    latencies = [c["latency_seconds"] for c in call_log if c["ok"]]
    report = {
        "model_id": model.model_id,
        "load_seconds_this_process": load_seconds,
        "rss_before_load_gb": rss_before,
        "rss_after_load_gb": rss_after_load,
        "rss_final_gb": rss_final,
        "total_model_calls": len(call_log),
        "failed_calls": sum(1 for c in call_log if not c["ok"]),
        "latency_seconds": {
            "min": min(latencies) if latencies else None,
            "max": max(latencies) if latencies else None,
            "avg": sum(latencies) / len(latencies) if latencies else None,
        },
        "call_log": call_log,
        "runs": summary,
    }
    (OUTPUT_DIR / "phase2_real_model_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== DONE ===")
    print(json.dumps({k: v for k, v in report.items() if k not in ("call_log", "runs")}, indent=2))


if __name__ == "__main__":
    main()
