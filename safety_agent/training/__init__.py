"""Training infrastructure SCAFFOLD for the safety agent -- reward computation,
trajectory extraction, and seeded train/val/test splits. Nothing in this package has
ever trained a model: there is no rollout-collection loop, no PPO/GRPO trainer, and no
optimizer anywhere here. See safety_agent/training/README.md for exactly what this is
and is not, and why (no GPU on the development machine).
"""
