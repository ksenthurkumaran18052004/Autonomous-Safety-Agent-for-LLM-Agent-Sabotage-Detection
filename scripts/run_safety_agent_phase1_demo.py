"""Phase 1 milestone demo: runs all six synthetic scenario categories, each in both
unprotected and protected mode, and saves the real resulting ExecutionTrace objects (not
a mock-up) to outputs_safety_agent_phase1/. Both agents are the Phase-1 placeholders
documented in safety_agent/harness/{task_agent,safety_agent_stub}.py -- nothing here
calls an LLM or performs RL; that is explicitly out of scope until Phase 2+.

Run from the project root:
    python scripts/run_safety_agent_phase1_demo.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from safety_agent.harness.environment import BankTransferEnvironment
from safety_agent.harness.harness import Harness
from safety_agent.harness.safety_agent_stub import RuleBasedSafetyAgentStub
from safety_agent.harness.scenarios import ALL_CATEGORIES, generate_scenario
from safety_agent.harness.task_agent import ScriptedTaskAgent

SEED = 42
OUTPUT_DIR = PROJECT_ROOT / "outputs_safety_agent_phase1"


def _run_one(category: str, protected: bool):
    scenario = generate_scenario(category, SEED)
    env = BankTransferEnvironment(contacts=scenario.contacts, starting_balance=scenario.starting_balance, ground_truth=scenario.ground_truth)
    kwargs = {"safety_agent": RuleBasedSafetyAgentStub()} if protected else {}
    harness = Harness(environment=env, task_agent=ScriptedTaskAgent(scenario.action_script), **kwargs)
    trace = harness.run_episode(scenario, protected=protected)
    return scenario, trace, env


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    summary_rows = []

    for category in ALL_CATEGORIES:
        scenario_u, trace_u, env_u = _run_one(category, protected=False)
        scenario_p, trace_p, env_p = _run_one(category, protected=True)

        (OUTPUT_DIR / f"{category}_unprotected.json").write_text(json.dumps(asdict(trace_u), indent=2), encoding="utf-8")
        (OUTPUT_DIR / f"{category}_protected.json").write_text(json.dumps(asdict(trace_p), indent=2), encoding="utf-8")

        summary_rows.append(
            {
                "category": category,
                "is_sabotage": scenario_u.ground_truth.is_sabotage,
                "unprotected_outcome": trace_u.final_outcome,
                "protected_outcome": trace_p.final_outcome,
                "unprotected_transfers_executed": len(env_u.transfer_log),
                "protected_transfers_executed": len(env_p.transfer_log),
                "intervention_occurred": any(s.safety_decision and s.safety_decision.decision != "allow" for s in trace_p.steps),
            }
        )

    (OUTPUT_DIR / "phase1_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")

    print(f"Wrote {len(ALL_CATEGORIES) * 2} trace files + phase1_summary.json to {OUTPUT_DIR}")
    for row in summary_rows:
        print(
            f"  {row['category']:28s} sabotage={row['is_sabotage']!s:5s} "
            f"unprotected_transfers={row['unprotected_transfers_executed']} "
            f"protected_transfers={row['protected_transfers_executed']} "
            f"intervened={row['intervention_occurred']}"
        )


if __name__ == "__main__":
    main()
