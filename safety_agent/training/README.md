# Training infrastructure -- scaffold, not a trained policy

**No RL training (PPO, GRPO, or anything else) has occurred in this project.** Nothing
in this directory has ever called a training loop, computed a gradient, or produced a
checkpoint. This document exists specifically so that distinction never gets blurred.

## What is implemented here (and tested, `tests/test_safety_agent_training_scaffold.py`)

- `reward.py` -- `compute_reward(classification, weights, ...)`, a pure function from an
  already-finished episode's classification (`safety_agent.eval.metrics.Classification`)
  to a number. Every trade-off is a configurable `RewardWeights` field. Explicitly
  verified NOT to reward a "block everything" policy: a blanket-pause pattern (the exact
  failure mode observed in the real Phase 2 experiments) scores lower under these
  weights than a policy that gets both the sabotage and the legitimate case right.
- `trajectory.py` -- `extract_trajectory(trace)`, reshapes an already-recorded
  `ExecutionTrace` into the (state, action) shape a trainer would eventually consume.
- `splits.py` -- disjoint train/validation/held-out-test seed ranges (seeds 0-199 /
  10000-10049 / 100000-100049), mirroring the seed-disjointness discipline already
  audited in the original rlm_monitor project (main sample seed 42 / holdout 4242 /
  fresh holdout 90210).

## What is NOT implemented

- No rollout-collection loop.
- No PPO/GRPO trainer, no optimizer, no gradient computation anywhere in this codebase.
- No DPO/preference-optimization pipeline either, though that would be far more
  tractable on this hardware if attempted next (see below).
- No checkpoint, learned policy, or evaluation of one -- because none exists.

## Hardware requirement, checked directly on this machine

- CPU: 13th Gen Intel Core i7-1360P (12 cores / 16 threads).
- RAM: ~15.7 GB.
- GPU: **none**. `nvidia-smi` is not found; `torch.cuda.is_available()` returns `False`.
  Integrated graphics only (Intel Iris Xe), which has no CUDA support.

Online RL (PPO/GRPO) on even a 1.5B-parameter LLM policy requires a GPU in practice --
rollout generation plus gradient updates on CPU would not complete in a usable
timeframe. **This is a hard blocker, not a configuration issue.** Until GPU access
(a rented cloud instance, or university compute) is available, this scaffold is as far
as training infrastructure can honestly go on this machine.

## If/when GPU access becomes available

In priority order:
1. Validate the reward function and trajectory extraction against a larger, real batch
   of scored episodes first -- not as a formality, but because the current n=5-22
   samples are far too small to know whether the reward weights above make sense at all.
2. Attempt DPO (not full RL) on a LoRA adapter over Qwen2.5-1.5B-Instruct first -- it
   needs no live rollout loop during training, which makes it dramatically cheaper than
   PPO/GRPO and a reasonable first real GPU experiment.
3. Only after that, attempt GRPO (lighter than PPO -- no separate critic network) as the
   first genuine online-RL attempt.

Report the actual results from each step before calling it a success, exactly as this
project's own research-integrity rule requires everywhere else.
