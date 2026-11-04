"""New research direction: an autonomous, trainable safety agent that supervises a
separate task-execution agent inside a controlled, intercepting execution harness.

This package is additive. It does not import from, modify, or depend on `rlm_monitor`'s
evaluation pipeline being run first -- `rlm_monitor` remains a frozen set of comparison
baselines (see outputs_v3/, outputs_recursive/, outputs_cross_chunk/). The only reuse is
explicit, narrow, and imported (never copy-pasted): `rlm_monitor.identity._normalize` /
`_edit_distance`, used by this package's Phase-1 placeholder safety agent.

Phase 1 (current): environment + harness + tool-call interception, with BOTH agents as
deterministic placeholders (a scripted task agent, a rule-based safety-agent stub) --
purely to prove the harness's plumbing (interception, enforcement, deterministic replay)
works before any real model is introduced. Phase 2 replaces the placeholders with real
LLMs; nothing in harness.py needs to change when that happens, since both agents are
defined against Protocol interfaces.
"""
