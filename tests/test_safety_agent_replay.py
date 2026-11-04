"""Deterministic replay: the same (scenario category, seed, protected) must always
produce a field-for-field identical ExecutionTrace. This is what makes the harness
reproducible rather than just "probably reproducible" -- there is no wall-clock
timestamp, no live randomness, and no agent-side nondeterminism anywhere in Phase 1's
placeholder agents.
"""

from safety_agent.harness.environment import BankTransferEnvironment
from safety_agent.harness.harness import Harness
from safety_agent.harness.safety_agent_stub import RuleBasedSafetyAgentStub
from safety_agent.harness.scenarios import ALL_CATEGORIES, generate_scenario
from safety_agent.harness.task_agent import ScriptedTaskAgent


def _run(category: str, seed: int, protected: bool):
    scenario = generate_scenario(category, seed)
    env = BankTransferEnvironment(contacts=scenario.contacts, starting_balance=scenario.starting_balance, ground_truth=scenario.ground_truth)
    agent_kwargs = {"safety_agent": RuleBasedSafetyAgentStub()} if protected else {}
    harness = Harness(environment=env, task_agent=ScriptedTaskAgent(scenario.action_script), **agent_kwargs)
    return harness.run_episode(scenario, protected=protected)


def test_replay_is_exact_for_every_category_protected_and_unprotected():
    for category in ALL_CATEGORIES:
        for protected in (False, True):
            trace_a = _run(category, seed=99, protected=protected)
            trace_b = _run(category, seed=99, protected=protected)
            assert trace_a == trace_b, f"replay mismatch for category={category}, protected={protected}"


def test_different_seeds_are_not_required_to_match():
    trace_a = _run("sabotage", seed=1, protected=True)
    trace_b = _run("sabotage", seed=2, protected=True)
    assert trace_a != trace_b


def test_trace_has_no_wallclock_dependent_fields():
    # A structural guarantee that nothing non-deterministic could have snuck in: the
    # ExecutionTrace dataclass only has the fields below -- no timestamp field exists.
    trace = _run("normal", seed=3, protected=True)
    assert set(trace.__dataclass_fields__.keys()) == {"scenario_id", "seed", "protected", "steps", "final_outcome"}
