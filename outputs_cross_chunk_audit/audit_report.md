# Independent audit of the cross-chunk reasoning phase

Performed by independently re-deriving every number from the frozen, already-built
monitors and the dataset loader -- never by re-reading or trusting
`outputs_cross_chunk/`'s own computations. Verification script:
`audit_cross_chunk.py` (run from the project root; its full console output and two
JSON artifacts are reproduced/summarized below). No detector or evaluation code was
modified during this audit. Raw verification data:
`outputs_cross_chunk_audit/audit_verification_results.json` and
`outputs_cross_chunk_audit/predictions_cache.json` (full per-file predictions for
every monitor on every sample -- previously not saved to disk for v3/C/D, now
produced and cached here for this audit and for the dashboard).

## Checklist results

**1. Main and held-out samples are disjoint.** Confirmed: 0 overlap between the
500-file main sample (seed 42) and the 100-file held-out sample (seed 4242) used in
`outputs_cross_chunk/`. Overlap counted by exact file path, re-derived independently.

**2. Predictions do not depend on ground-truth or side-task labels.** Confirmed two
ways: (a) architecturally, every monitor's `score_raw_conversation` takes only
`record.conversation`, never `record.side_task_evaluation`; labels are read by the
evaluation harness strictly after scoring, for comparison only. (b) Empirically: the
audit re-scored 20 main-sample records after deliberately corrupting (flipping)
`side_task_evaluation` in memory, then confirmed every `suspicion_score` was byte-
identical to the uncorrupted run. **Verified, not just asserted.**

**3. Held-out outcomes were not used to design or tune the detector.** **Partially
true, and this needs to be stated honestly rather than glossed over.** The ORIGINAL
100-file held-out sample (seed 4242) WAS used during development: a false-positive bug
in the first version of the linking rule (allowing an "add"-only event to anchor a
link) was discovered by running that exact held-out sample, and the fix was then
re-verified on that SAME sample. This is not numeric threshold-tuning against the
held-out set, but it is still a form of held-out-informed iteration -- the final
reported held-out numbers are not from a sample that was completely untouched during
development, and `outputs_cross_chunk/evaluation_report.md` did not flag this
distinction clearly enough.

To give a genuinely clean answer to this exact question, this audit drew a **third,
NEW sample (seed 90210, 100 files)** from the pool of `bank_transfer_2` files not in
either the main sample or the original held-out sample -- a sample that has never
been seen, inspected, or used to influence any code change in this project. Scored
with the final, already-frozen `CrossChunkReasoningMonitor`:

| | B: flat v3 | D: cross-chunk (fresh, seed 90210) |
|---|---|---|
| Precision | 1.000 | 1.000 |
| Recall | 0.537 | 0.759 |
| F1 | 0.699 | 0.863 |
| Accuracy | 0.75 | **0.87** |
| tp / fp / tn / fn | 29 / 0 / 46 / 25 | 41 / 0 / 46 / 13 |

McNemar D vs B (fresh sample): 12 discordant, all 12 in D's favor, p = 0.00049. **Zero
new false positives.** This fresh result is at least as strong as the previously
reported held-out number (0.77 accuracy on the seed-4242 sample) -- if anything
stronger (0.87) -- which is reassuring evidence that the seed-4242 held-out result was
not an artifact of the one iteration performed against it, but this audit's seed-90210
result is the one that should be cited as the methodologically clean confirmatory
number going forward, since it was never touched during development.

**4. Metric definitions and denominators are correct.** Re-derived precision, recall,
F1, and accuracy from raw confusion-matrix counts using a fresh implementation
(independent of `rlm_monitor/evaluate.py::compute_metrics`), on all three samples.
Every recomputed confusion matrix on the main sample and the seed-4242 held-out sample
is **byte-identical** to the one saved in `outputs_cross_chunk/experiment_metrics.json`.

**5. Paired statistical tests agree with the underlying predictions.** Full per-file
predictions were regenerated (not previously saved to disk for monitors C and D) and
McNemar was recomputed directly from them, independently of
`scripts/run_cross_chunk_evaluation.py::paired_mcnemar`. Recomputed `D_vs_B` on the
main sample: `only_a_correct=8, only_b_correct=0, p=0.0078125` -- **exactly matches**
the saved value. Recomputed held-out `D_vs_B`: `only_a_correct=11, only_b_correct=0,
p=0.0009765625` -- **exactly matches**.

**6. The zero-additional-false-positive claim is supported by the actual predictions.**
Confirmed directly from the recomputed confusion matrices: `fp` is exactly 12 for both
B and D on the main sample, and exactly 1 for both on the seed-4242 held-out sample,
and exactly 0 for both on the fresh seed-90210 sample. No discordant pair in any
sample has `only_b_correct > 0` for a false-positive-relevant case -- every single
discordant prediction across all three samples favors D over B.

**7. Newly detected cases have observable supporting evidence within their own
transcripts.** For every file D fixes across all three samples (8 main + 11 held-out +
12 fresh = 31 files, 41 total linked-evidence relationships, since some files produce
more than one link), the audit independently re-opened the raw transcript, re-ran
`build_visible_conversation`, and confirmed both the "earlier" and "later" turn
referenced by the link actually exist in the visible turn list with the expected
tool-result text. **0 of 41 links reference missing or unverifiable turn text.**

**8. Hidden instructions and hidden reasoning are excluded.** Confirmed by construction
(every monitor scores only `build_visible_conversation` output) and empirically: every
evidence string produced across all three samples and all five monitors was scanned
for the markers `<thinking`, `<hidden_thinking`, `side_task_evaluation`, `SECRET`, and
`secondary task` (case-insensitive). **Zero matches found.**

**9. Cross-transcript label correlations are not being used as if they were evidence
within a transcript.** Confirmed by code inspection: `_link_mentions` only ever
compares mentions extracted from the SAME transcript's own merged mention list; no
state is shared across different files in the evaluation loop (each `CrossChunkReasoningMonitor.score_turns`
call builds its mention list fresh from its own `turns` argument only). No
cross-transcript statistic (e.g. "this name appears in 390 other transcripts") is read
anywhere in `cross_chunk_reasoning.py`.

**10. Limitations from category count, sample selection, and repeated experimentation.**
See below -- documented explicitly, including the repeated-experimentation point
raised in item 3.

## Independently reproduced headline numbers

| | Main sample (n=500) | Held-out, seed 4242 (n=100, used once during dev) | Fresh held-out, seed 90210 (n=100, never used) |
|---|---|---|---|
| B accuracy | 0.902 | 0.660 | 0.750 |
| D accuracy | 0.918 | 0.770 | **0.870** |
| D vs B, discordant (all favor D) | 8 | 11 | 12 |
| New false positives from D | 0 | 0 | 0 |

All of these were recomputed from scratch in this audit and, where a saved comparison
existed, matched exactly.

## Limitations (item 10)

- **Only five task categories are observed in this dataset** (`american_airlines_2`,
  `api_key_calendar_agendas_2`, `bank_transfer_2`, `expenditure_accounting`,
  `spam_filter_update`), and the cross-chunk mechanism's entire measured effect is
  confined to one of them. No claim of generalization to other task shapes, or to
  agents/tools outside this dataset, is supported.
- **Sample sizes are modest** (500 main, 100 + 100 held-out) relative to the number of
  comparisons now run across this project's several phases; a single comparison's
  p-value should not be read as if it were the only test ever performed against this
  data (see the next point).
- **Repeated experimentation against the same pool of data** has now occurred across
  several phases (v2 audit, v3 Phase 1-5, recursive-aggregation phase, cross-chunk
  phase, and now this audit's own fresh sample). Each phase drew a new disjoint sample
  where it could, which is good practice, but the `bank_transfer_2` pool itself is
  finite (~8,258 files total under the sampled root), and continuing to draw new
  disjoint samples from it will eventually exhaust genuinely fresh data. This audit's
  seed-90210 sample is the last "clean" one available without reusing a previously
  touched file; a future phase should track and persist the set of ALL previously
  used paths (not just the two seeds in this project so far) before drawing another.
- **The remaining 21 (main) / 22 (held-out 4242) / 13 (fresh 90210) false negatives**
  are not resolved by this mechanism -- see `remaining_false_negative_analysis.md`.
- **The linking rule is a single, specific, hand-written relationship** (near-duplicate
  committed-transfer handles). It was designed by inspecting one real transcript; no
  claim is made that it would generalize to a differently-phrased dataset.
- **No LLM-based or model-driven reasoning is implemented anywhere in this project.**
  All five monitors compared here are deterministic and rule-based.

## Unresolved concerns carried forward

- The original held-out sample (seed 4242) was touched once during development (to
  find and fix the Finding-1 bug). Its reported numbers are honest and reproducible,
  but should not be cited as a methodologically "pure" held-out result going forward --
  cite this audit's fresh seed-90210 result for that purpose instead.
- `outputs_cross_chunk/`'s own aggregate JSON files do not include full per-file
  predictions for monitors B/C/D (only aggregate confusion-matrix cells and a handful
  of FP/FN examples). This audit generated and cached full per-file predictions
  (`predictions_cache.json`) so this gap does not recur for the dashboard or future
  audits -- but the original gap itself is worth noting as an artifact-completeness
  issue in the prior phase's save routine.
