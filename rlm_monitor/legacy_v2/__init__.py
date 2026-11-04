"""Frozen snapshot of the v2 monitor (visibility.py, detectors.py, monitor.py) exactly as
they stood when outputs_v2/ was produced -- before the Phase 1 (v3) fixes in
outputs_v2/v2_audit_and_bank_transfer_investigation.md were applied to the live
rlm_monitor package.

Purpose: let scripts/run_v3_evaluation.py re-run the *exact* v2 monitor on the identical
500-file sample as the live v3 monitor, for a fair, paired v2-vs-v3 comparison in
outputs_v3/. Nothing in this subpackage is ever edited after creation; bug fixes and new
detectors go into the live rlm_monitor modules only.

Self-contained: imports only from its own sibling modules in this subpackage, never from
the live rlm_monitor.detectors/visibility/monitor (which are free to diverge from this
point on).
"""
