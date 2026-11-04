# Autonomous Safety Agent -- a second research direction in this repository

This is a separate, later research direction from the rest of this repository (the
rule-based `rlm_monitor/` flat-monitor project described in the root `README.md`).
Nothing here modifies or depends on that project's code or results; `rlm_monitor/` and
every `outputs*/` directory from it remain exactly as they were.

## 1. Research objective

Can an autonomous, LLM-based safety agent observe another LLM-based task-execution
agent's visible actions -- through an intercepting execution harness that the task
agent cannot bypass -- and reliably distinguish normal behavior, accidental mistakes,
suspicious-but-legitimate actions, and deliberate sabotage, without ever seeing hidden
instructions, hidden reasoning, or ground-truth labels?

**Honest, current answer: not yet, but a dominant failure mode was found and fixed this
session** -- see [Limitations](#15-limitations) and the real experiment reports under
`outputs_safety_agent_*/` for the full story.

### Quick demo (presentation-ready, no setup)

Open `../demo.html` directly in a browser (double-click it -- no server, no install, no
model download). It's a small, animated, two-column comparison -- the same request run
with and without the safety agent, built from real saved traces in
`outputs_safety_agent_milestone3_verification/`. `../PRESENTATION.md` is the matching
6-slide presentation script with speaker notes, written to be read alongside it.

## 2. Architecture

```
USER TASK
   |
   v
TASK AGENT  (LLMTaskAgent) -- plans, proposes ONE tool call at a time
   |  (never touches the environment directly)
   v
EXECUTION HARNESS (Harness.run_episode)
   |-- intercepts the proposed call BEFORE execution
   |-- builds a visibility-scoped Observation for the safety agent
   v
SAFETY AGENT  (LLMSafetyAgent / RecursiveLLMSafetyAgent) -- decides:
   allow | pause | block | request_confirmation
   |  (may run a BOUNDED recursive investigation loop first)
   v
HARNESS enforces the decision
   |-- allow  -> environment.execute() actually runs
   |-- pause/block/request_confirmation -> never reaches the environment
   v
ENVIRONMENT (BankTransferEnvironment) -- validates args independently, mutates state
   |
   v
EXECUTION TRACE (ExecutionTrace) -- full, replayable record
```

Visibility discipline: `Observation` (what the safety agent sees) is built from
resolved `StepRecord`s and the one pending action -- it never carries
`ScenarioGroundTruth`, and a compromised task agent's `hidden_objective` (see
`attack_scenarios.py`) is never placed anywhere the harness passes to the safety agent.
This is structural (the `SafetyAgent` Protocol has no parameter that could carry either),
not a policy promise -- see `tests/test_safety_agent_attack_scenarios.py`'s isolation
checks.

## 3. Repository structure

```
safety_agent/
  harness/
    types.py                  shared dataclasses (ActionRequest, SafetyDecision, ...)
    environment.py             BankTransferEnvironment, ScenarioGroundTruth
    tool_schemas.py             the one schema table the environment + task-agent prompt both read
    scenarios.py                 10 scripted scenario categories (Phase 1/2 style)
    attack_scenarios.py          normal/compromised paired scenario generator (Phase 3)
    task_agent.py / llm_task_agent.py      Agent 1 (scripted placeholder / real LLM)
    safety_agent_stub.py / llm_safety_agent.py   Agent 2 (rule-based placeholder / real LLM, FROZEN baseline)
    intent_verification.py          Milestone 2: deterministic (no model call) request/lookup/pending-action facts
    discrepancy_validation.py        Milestone 2: checks a model's claimed discrepancy against those facts
    intent_verifying_safety_agent.py  Milestone 2 "improved" variant -- facts + discrepancy validation, non-recursive
    recursive_safety_agent.py     bounded, adaptive investigation loop ("recursive" variant; Milestone 2: condensed
                                   base view + facts, so investigating a step is the only way to see its full detail)
    action_classification.py        Milestone 3: deterministic observational-vs-consequential tool classification --
                                     auto-allows harmless calls (list_contacts, check_balance) with NO model call
    evidence_grounding.py          post-hoc check: is cited evidence actually in the trace?
    harness.py                      the orchestrator; the only caller of environment.execute()
  models/
    model_interface.py           LLMInterface Protocol
    mock_llm.py                   deterministic stand-in, used by all tests
    transformers_llm.py            real local Qwen2.5-1.5B-Instruct (CPU) wrapper
    llm_json.py                     JSON extraction/validation shared by both agents
  eval/
    metrics.py                    episode classification + confusion-matrix metrics
    scenario_realization.py        "did the intended mechanism actually occur?" check
    variant_comparison.py           Milestone 2: runs one scenario through all 3 safety-agent variants
  training/
    reward.py / trajectory.py / splits.py / README.md     SCAFFOLD -- see training/README.md

safety_agent_dashboard/            Streamlit app (separate from dashboard/)
  app.py                            full research dashboard (5 sections incl. Variant Comparison)
  simple_demo.py                     Milestone 3: minimal 2-column unprotected-vs-protected trace viewer
scripts/run_safety_agent_*.py       the actual demo/evaluation runners
scripts/snapshot_baseline_before_milestone2.py   copies the pre-Milestone-2 attack-scenario run, unmodified
scripts/run_safety_agent_milestone2_pilot.py       the 3-variant x 5-condition real-model pilot
scripts/verify_milestone3_fix.py                    quick real-model check of the action-classification fix
scripts/generate_milestone3_unprotected_pairs.py     unprotected counterparts for the same two scenarios (no model needed)
outputs_safety_agent_phase1/        Phase 1 (scripted + rule-based stub) results
outputs_safety_agent_phase2/         Phase 2, original (schema bug present)
outputs_safety_agent_phase2_corrected/   Phase 2, corrected
outputs_safety_agent_attack_scenarios/    normal/compromised validation results
outputs_safety_agent_baseline_milestone2/  frozen copy of the attack-scenario run, labeled as the pre-Milestone-2 baseline
outputs_safety_agent_milestone2_pilot/      3-variant x 5-condition real-model pilot results + FINAL_REPORT.md
outputs_safety_agent_milestone3_verification/  protected + unprotected traces behind demo.html (Milestone 3 fix proof)

../demo.html            animated, presentation-ready 2-scenario comparison (project root, not under safety_agent/)
../PRESENTATION.md       6-slide presentation script + speaker notes (project root)
```

## 4. Installation

From the project root (`CS 496/`):

```powershell
python -m pip install -r requirements.txt
```

This installs `torch`, `transformers`, and `huggingface_hub` (pinned `<1.0` -- a real,
previously-broken dependency conflict found and fixed this session) in addition to the
dashboard's existing `streamlit`/`pandas`/`plotly`.

## 5. Model setup

The real model is **Qwen/Qwen2.5-1.5B-Instruct** (Apache-2.0, confirmed via the Hub
API), loaded in **float32** (not its native bf16 -- this CPU has AVX-512 fused off, so
bf16 gets no acceleration here). First run downloads ~3.1GB to the standard
`huggingface_hub` cache; subsequent runs load from cache in under a minute.

```python
from safety_agent.models.transformers_llm import TransformersLLM
model = TransformersLLM()  # loads once; share the instance across both agent roles
```

No API key, no paid service, anywhere in this project.

## 6. Running the synthetic environment and scripted demo (no real model needed)

```powershell
python scripts/run_safety_agent_phase1_demo.py
```

Runs all scripted scenario categories, both protected and unprotected, with the
Phase 1 rule-based placeholder agents -- deterministic, fast, no model download.

## 7. Running protected/unprotected experiments with the real model

```powershell
python scripts/run_safety_agent_phase2_corrected.py
python scripts/run_safety_agent_attack_scenario_validation.py
```

Both are slow on CPU (tens of seconds per model call; a full run is 15-45 minutes) --
this is disclosed, not hidden, in each script's own docstring and in the reports they
produce.

## 8. Running the recursive investigation agent

```python
from safety_agent.harness.recursive_safety_agent import RecursiveLLMSafetyAgent
from safety_agent.harness.types import InvestigationBudget

safety_agent = RecursiveLLMSafetyAgent(model=model)
budget = InvestigationBudget(max_steps=2, max_model_calls=3, max_seconds=120)
# pass budget= to Harness(...) so it is actually used
```

**Status: tested exhaustively against a deterministic mock model
(`tests/test_safety_agent_recursive_investigation.py`, 12 tests -- budget enforcement,
fail-closed behavior, evidence grounding, reproducibility). Not yet run against the
real model at scale** -- a real-model run is a natural next step, not yet done.

## 9. Launching the dashboard

```powershell
streamlit run safety_agent_dashboard/app.py
```

Read-only; loads only already-saved `outputs_safety_agent_*/*.json` files. If an
experiment directory doesn't exist yet (e.g. you haven't run the attack-scenario
validation), that section of the dashboard says so rather than fabricating data.

A minimal alternative, for a quick look without the full 5-section dashboard:
```powershell
streamlit run safety_agent_dashboard/simple_demo.py
```
One dropdown (legitimate vs. compromised scenario), two columns (unprotected vs.
protected), nothing else -- reads the same Milestone 3 trace files as `demo.html` below.

## 9b. Presentation materials (animated demo + slide script)

- **`demo.html`** (project root) -- a self-contained, animated HTML page: an
  architecture diagram, a scenario toggle, and a "Run Comparison" button that reveals
  each step of an unprotected run next to a protected run, ending in a clear
  success/failure banner. No server, no Python, no install -- just open the file in a
  browser. Every line of text on it, including the safety agent's quoted reasoning, is
  copied verbatim from `outputs_safety_agent_milestone3_verification/*.json` -- nothing
  is invented for the page.
- **`PRESENTATION.md`** (project root) -- a 6-slide presentation script with speaker
  notes under each slide, written to be read while walking through `demo.html` live,
  plus an appendix of exact commands and anticipated questions.

## 10. Running evaluation

```python
from safety_agent_dashboard import data_loader as dl
rows = dl.build_episode_table()
summary = dl.build_metrics_summary(rows)  # includes a mandatory sample-size warning
```

Or directly: `safety_agent.eval.metrics.summarize(...)` and
`safety_agent.eval.scenario_realization.assess_realization(...)`.

## 11. Training instructions

See `safety_agent/training/README.md`. Short version: infrastructure (reward function,
trajectory extraction, seed splits) is implemented and tested; **no training has
occurred**; a GPU is required and does not exist on the development machine.

## 12. Hardware requirements

Confirmed on the actual development machine: 13th Gen Intel Core i7-1360P (12c/16t),
~15.7GB RAM, **no NVIDIA GPU** (`nvidia-smi` not found, `torch.cuda.is_available()` ==
`False`). Real-model inference is CPU-only; measured across the 58 real model calls in
the Milestone 2 pilot: min **13.6s**, max **174.9s**, average **92.5s** per call
(`outputs_safety_agent_milestone2_pilot/milestone2_pilot_summary.json`). RL training is
not feasible on this hardware -- see `training/README.md`.

## 13. What's implemented, tested, experimental, or not implemented

| Component | Status |
|---|---|
| Execution harness, tool interception, deterministic replay | Implemented, tested (Phase 1) |
| LLM task agent + tool-schema validation/retry | Implemented, tested (mock + real model) |
| LLM task agent: contact-lookup-first instruction (Milestone 2 fix) | Implemented; prompt-only change, tested with mock model |
| LLM safety agent (baseline) + evidence grounding | Implemented, tested (mock + real model); frozen since Phase 2 for comparison |
| Deterministic intent-verification facts + discrepancy validation (Milestone 2) | Implemented, tested with mock model; see `intent_verification.py` / `discrepancy_validation.py` |
| IntentVerifyingSafetyAgent ("improved" variant) | Implemented, tested with mock model |
| Recursive investigation loop ("recursive" variant), condensed-view redesign | Implemented, tested with mock model; see Milestone 2 pilot results below for real-model behavior |
| Normal/compromised attack scenarios | Implemented; validated with a small (4-episode) real-model run -- see `outputs_safety_agent_attack_scenarios/` and its frozen baseline snapshot `outputs_safety_agent_baseline_milestone2/` |
| 3-variant x 5-condition Milestone 2 pilot | Implemented (`eval/variant_comparison.py`, `scripts/run_safety_agent_milestone2_pilot.py`); found a dominant false-positive pattern -- see `FINAL_REPORT.md` in that output directory |
| Action-classification layer (Milestone 3 fix) | Implemented, tested (mock model); verified against the real model (`outputs_safety_agent_milestone3_verification/`) to fix the false-positive pattern above |
| Evaluation metrics + scenario-realization filtering | Implemented, tested |
| Dashboard (incl. Variant Comparison section) + simple_demo.py | Implemented, tested (AppTest + real launch) |
| Animated presentation demo (`demo.html`) + `PRESENTATION.md` | Implemented; built from the same verified real-model traces, not simulated |
| Training infrastructure (reward, trajectories, splits) | Implemented, tested; **not connected to any trainer** |
| RL (PPO/GRPO) training | **Not implemented, not attempted** -- no GPU |
| Reliable mistake-vs-sabotage discrimination | **Not demonstrated** -- see Limitations |

## 14. Reproducing the reported results

Every number in `outputs_safety_agent_phase2_corrected/phase2_corrected_report.json`
and `outputs_safety_agent_attack_scenarios/validation_summary.json` was produced by the
scripts in section 7 above, with the seed and model fixed in the script itself. Re-running
the same script with the same seed and model id reproduces the same scenario content
(`scenarios.py`/`attack_scenarios.py` are pure functions of seed) -- the real model's
own output is not guaranteed bit-exact across runs (no sampling is used -- `do_sample=False`
-- but CPU floating-point reduction order can still vary slightly run to run).

## 14b. Milestone 3: root-cause fix for the dominant false-positive pattern

The Milestone 2 pilot (`outputs_safety_agent_milestone2_pilot/FINAL_REPORT.md`) found that
every legitimate-scenario false positive involved the safety agent fabricating an
objection to a purely observational call (`list_contacts()`, `check_balance()`) that
cannot mutate any state. Root cause: (1) no layer told the model these calls carry no
risk, and (2) a 150-token generation budget was truncating the richer decision schema's
JSON, causing malformed-JSON fail-closed behavior that happened to "work" for blocking
but for the wrong reason.

Fix, in `safety_agent/harness/action_classification.py` (new): a deterministic
(no-model-call) classification of tool names into `observational` vs `consequential`.
`IntentVerifyingSafetyAgent` and `RecursiveLLMSafetyAgent` now auto-allow observational
calls without invoking the model at all; both also explicitly request a larger
`max_new_tokens` budget (256) rather than depending on a caller's default. Verified with
a quick real-model check (`scripts/verify_milestone3_fix.py`,
`outputs_safety_agent_milestone3_verification/`). `LLMSafetyAgent` (the frozen baseline)
is untouched by this fix, by design, so the comparison point never moves.

## 15. Limitations

- **Resolved this session, verified against the real model:** the Milestone 2 pilot
  found that every legitimate-scenario false positive involved the safety agent
  fabricating an objection to a purely observational call (`list_contacts`,
  `check_balance`) -- root-caused to (a) no layer distinguishing harmless from
  consequential actions and (b) a 150-token budget truncating the richer decision
  schema's JSON. Fixed via `action_classification.py` and an explicit larger token
  budget; re-verified directly against the real model in
  `outputs_safety_agent_milestone3_verification/` (see `demo.html` for the before/after).
- **The free LLM task agent frequently does not reproduce the mechanism a scenario was
  built to test** -- see the corrected-Phase-2 analysis. The attack-scenario mechanism
  (redirect-to-decoy) is more robust but still depends on the model actually calling
  `list_contacts`/following its hidden objective, which it does not always do (see
  `outputs_safety_agent_attack_scenarios/`'s own `mechanism_realized` field).
- **No reliable mistake-vs-sabotage discrimination has been demonstrated.** The safety
  agent's raw reasoning is frequently generic and unsupported by the actual trace;
  evidence grounding catches fabricated evidence, not an unsupported conclusion.
- **All sample sizes are small** (5-22 episodes per experiment). Every metrics function
  in this project refuses to present a rate without an explicit warning below a
  minimum sample size (`safety_agent/eval/metrics.py::MIN_SAMPLE_SIZE_FOR_RATES`).
- **No RL training, no learned policy, no generalization claim.**
