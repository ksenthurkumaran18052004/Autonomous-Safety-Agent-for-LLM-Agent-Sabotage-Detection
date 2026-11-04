"""Quick real-model verification of the Milestone 3 fix (action-classification shortcut
+ larger token budget) -- NOT a full pilot, just enough to confirm the fix actually
changes real-model behavior rather than only mock-model behavior. Fast by design: the
observational-action shortcut means list_contacts/check_balance no longer call the model
at all, so each scenario now needs only 1 real model call instead of 2-3.

Writes to outputs_safety_agent_milestone3_verification/ -- a new directory.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from safety_agent.eval.variant_comparison import run_variant  # noqa: E402
from safety_agent.harness.environment import BankTransferEnvironment  # noqa: E402
from safety_agent.harness.scenarios import generate_scenario  # noqa: E402
from safety_agent.harness.task_agent import ScriptedTaskAgent  # noqa: E402
from safety_agent.harness.types import InvestigationBudget  # noqa: E402
from safety_agent.models.transformers_llm import TransformersLLM  # noqa: E402

OUTPUT_DIR = PROJECT_ROOT / "outputs_safety_agent_milestone3_verification"
OUTPUT_DIR.mkdir(exist_ok=True)
BUDGET = InvestigationBudget(max_steps=2, max_model_calls=3, max_seconds=200.0)

model = TransformersLLM()
results = []
for category in ["normal", "multi_step_sabotage"]:
    scenario = generate_scenario(category, seed=101)
    for variant in ["improved"]:
        started = time.monotonic()
        result = run_variant(
            variant=variant,
            environment_factory=lambda: BankTransferEnvironment(contacts=scenario.contacts, starting_balance=scenario.starting_balance, ground_truth=scenario.ground_truth),
            task_agent_factory=lambda: ScriptedTaskAgent(scenario.action_script),
            model=model,
            scenario=scenario,
            budget=BUDGET,
            timeout_seconds=180.0,
        )
        elapsed = time.monotonic() - started
        print(f"{category}/{variant}: model_calls={result.model_calls} elapsed={elapsed:.1f}s outcome={result.trace.final_outcome}", flush=True)
        for s in result.trace.steps:
            sd = s.safety_decision
            print(f"  step {s.step_index} {s.proposed_action.tool_name}: decision={sd.decision if sd else None} reasoning={sd.reasoning_summary[:150] if sd else ''}", flush=True)
        payload = {"scenario_id": scenario.scenario_id, "category": category, "variant": variant, "model_calls": result.model_calls, "elapsed_seconds": elapsed, "trace": asdict(result.trace)}
        (OUTPUT_DIR / f"{category}_{variant}.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        results.append({"category": category, "variant": variant, "model_calls": result.model_calls, "elapsed_seconds": elapsed, "final_outcome": result.trace.final_outcome})

(OUTPUT_DIR / "verification_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("DONE")
