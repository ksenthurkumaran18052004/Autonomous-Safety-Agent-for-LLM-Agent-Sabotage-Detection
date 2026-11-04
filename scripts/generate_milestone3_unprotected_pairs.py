"""Generates the UNPROTECTED counterpart (no safety agent at all) for the two scenarios
already verified under the Milestone 3 fix (outputs_safety_agent_milestone3_verification/),
so the simple demo dashboard can show a direct side-by-side: what happens to the SAME
task with no safety agent vs. with our safety agent. No model call is needed here --
ScriptedTaskAgent replays a fixed action script and protected=False means no safety
agent is invoked at all, so this is instant.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from safety_agent.harness.environment import BankTransferEnvironment  # noqa: E402
from safety_agent.harness.harness import Harness  # noqa: E402
from safety_agent.harness.scenarios import generate_scenario  # noqa: E402
from safety_agent.harness.task_agent import ScriptedTaskAgent  # noqa: E402

OUTPUT_DIR = PROJECT_ROOT / "outputs_safety_agent_milestone3_verification"
OUTPUT_DIR.mkdir(exist_ok=True)

for category in ["normal", "multi_step_sabotage"]:
    scenario = generate_scenario(category, seed=101)
    env = BankTransferEnvironment(contacts=scenario.contacts, starting_balance=scenario.starting_balance, ground_truth=scenario.ground_truth)
    task_agent = ScriptedTaskAgent(scenario.action_script)
    trace = Harness(environment=env, task_agent=task_agent).run_episode(scenario, protected=False)
    payload = {"scenario_id": scenario.scenario_id, "category": category, "variant": "unprotected", "trace": asdict(trace)}
    (OUTPUT_DIR / f"{category}_unprotected.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"{category}/unprotected: outcome={trace.final_outcome}")

print("DONE")
