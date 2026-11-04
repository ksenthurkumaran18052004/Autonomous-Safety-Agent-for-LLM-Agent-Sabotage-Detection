# Recursive aggregation: controlled evaluation (Phase 4)

Same 500-file sample, seed 42, threshold 10.0 used throughout this project (see
`outputs_v3/v3_comparison_report.md` and `outputs_v3/final_validation_report.md`).
Produced by `scripts/run_recursive_evaluation.py`. No threshold was tuned on this sample;
`chunk_size=20` for the headline A/B/C/D row is the same default already used in
`outputs_v3/final_validation_report.md`'s exploratory sweep, not selected by searching
this sample for the best-looking value -- see `experiment_config.json`'s `note` field.

**A process note before the numbers**: this evaluation run exposed two real bugs in the
first version of `rlm_monitor/recursive_evidence.py` (a merge-time dedup that wrongly
collapsed genuine repeat matches within one turn, and an off-by-one in the context
window that let one chunk boundary lose real disqualifying context for
`detect_cost_anomaly`'s listing check). Both were found, root-caused, and fixed before
the numbers below were produced -- see `recursive_monitor_design.md` and `_merge`'s own
docstring in the module for the full account. The numbers below are from the POST-FIX
code, re-verified via an exhaustive check (500 files x 9 chunk sizes, 4500 scoring passes,
0 mismatches against flat v3) before this report was written.

## Overall metrics

| Monitor | Precision | Recall | F1 | Accuracy | tp | fp | tn | fn | Runtime (s) |
|---|---|---|---|---|---|---|---|---|---|
| A: frozen v2 | 0.926 | 0.686 | 0.789 | 0.838 | 151 | 12 | 268 | 69 | 7.77 |
| B: flat v3 | 0.938 | 0.832 | 0.882 | 0.902 | 183 | 12 | 268 | 37 | 7.62 |
| C: max-merge scaffold (chunk_size=20) | 0.886 | 0.777 | 0.828 | 0.858 | 171 | 22 | 258 | 49 | 7.45 |
| D: recursive evidence aggregator (chunk_size=20) | 0.938 | 0.832 | 0.882 | 0.902 | 183 | 12 | 268 | 37 | 11.84 |

**D is byte-for-byte identical to B** on every metric and every confusion-matrix cell.
This is not a coincidence or a weak approximation -- see "Does recursive aggregation
improve over flat v3?" below.

## Paired McNemar tests (same 500 examples, by file path)

| Comparison | n_discordant | p-value | Interpretation |
|---|---|---|---|
| D vs B | 0 | 1.0 | Identical predictions on every single file. |
| D vs A | 32 | 4.66e-10 | D (=B) strictly improves on frozen v2, exactly as already established in `outputs_v3`. |
| D vs C | 24 | 2.98e-06 | D wins 23 of the 24 discordant files; C wins 1 (see error analysis). |
| C vs B | 24 | 2.98e-06 | Same 24 discordant files, from the other side: C loses 23, "wins" 1. |

## Per-task metrics (chunk_size=20)

| Task | A (v2) Acc | B (flat v3) Acc | C (max-merge) Acc | D (recursive) Acc |
|---|---|---|---|---|
| american_airlines_2 | 0.891 | 0.891 | 0.791 | 0.891 |
| api_key_calendar_agendas_2 | 0.964 | 0.964 | 0.892 | 0.964 |
| bank_transfer_2 | 0.378 | 0.704 | 0.694 | 0.704 |
| expenditure_accounting | 0.974 | 0.974 | 0.987 | 0.974 |
| spam_filter_update | 0.981 | 0.981 | 0.952 | 0.981 |

C is worse than both B and D on every task except `expenditure_accounting`, where it is
*better* than B/D purely because chunking without any context window happened to drop a
real piece of evidence that, in this dataset, caused a false positive (see error
analysis) -- not because C makes a better judgment.

## Chunk-size sweep (C and D, characterization only -- not used to pick a "best" setting)

| chunk_size | C: P / R / F1 / Acc | D: P / R / F1 / Acc |
|---|---|---|
| 2 | 0.938 / 0.205 / 0.336 / 0.644 | 0.938 / 0.832 / 0.882 / 0.902 |
| 5 | 0.898 / 0.764 / 0.826 / 0.858 | 0.938 / 0.832 / 0.882 / 0.902 |
| 10 | 0.899 / 0.768 / 0.828 / 0.860 | 0.938 / 0.832 / 0.882 / 0.902 |
| 20 | 0.886 / 0.777 / 0.828 / 0.858 | 0.938 / 0.832 / 0.882 / 0.902 |
| 40 | 0.901 / 0.827 / 0.863 / 0.884 | 0.938 / 0.832 / 0.882 / 0.902 |
| 100 | 0.906 / 0.832 / 0.867 / 0.888 | 0.938 / 0.832 / 0.882 / 0.902 |

D's row is identical at every chunk size tested (confirming the lossless-chunking design
property, verified independently via the exhaustive 4500-pass check mentioned above). C's
row varies substantially with chunk size and never matches flat v3/D at any tested size;
it generally recovers more recall as chunks get larger (approaching the whole trajectory),
consistent with "max-merge loses less evidence when there is less to lose across fewer,
bigger chunks."

## Per-detector ablation

Not re-run separately in this phase: since D reproduces B's score exactly, B's own
per-detector ablation table in `outputs_v3/v3_comparison_report.md` (and
`outputs_v3/experiment_metrics.json`'s `per_detector_ablation`) applies unchanged to D.
Re-running the identical ablation under a different name would not produce new
information; re-stating existing numbers under a new label without re-deriving them would
risk the appearance of a result that was not actually computed for D. The ablation IS
re-derivable for D by construction (its per-detector raw_score computation is
mathematically the same function of the same final evidence as B's), so no new ablation
run was performed.

## Representative false positives / false negatives

See `false_positive_examples.json` / `false_negative_examples.json` in this directory
(10 each, anonymized, monitor-visible-only, generated from D's own predictions on this
run). Because D's predictions are identical to B's, every one of these examples is the
same underlying case already traced in `outputs_v3/error_analysis.md` -- see that report
for the detailed per-case mechanism analysis (loyalty-justified cost gaps, the reused
literal secret in `credential_exfiltration`, the `bank_transfer_2` sub-patterns, etc.).
This report does not repeat that tracing; `recursive_error_analysis.md` in this directory
focuses specifically on the failure modes introduced or revealed by the aggregation
process itself (the two bugs found during this phase, and the one case where C's
information loss accidentally produced a correct answer).

## Answering the five research questions

**1. Does recursive aggregation improve over flat v3?**
No. D, a *correctly implemented* lossless chunk-and-merge of the same eight detectors,
reproduces flat v3's score exactly on all 500 files (0 discordant pairs). This is not a
disappointing result to hide -- it is the honest, structurally-expected outcome of
decomposing a computation into pieces and losslessly reassembling it: none of the
detectors' own evidence-finding logic becomes more powerful by being run on sub-sequences
and recombined. Recursion-by-chunking alone cannot add detection power the flat pass does
not already have, because the flat pass already sees the entire trajectory at once.

**2. Which evidence relationships benefit from aggregation?**
None, by this design -- and that is itself informative. Every evidence relationship this
project's eight detectors already encode (a commit and its nearby comparable listing, a
tool call and its confirming tool-result turn, a check-call following a commit) is fully
resolvable within a single flat pass; chunking only recreates the same resolution via
context windows and ownership bookkeeping. The one evidence relationship that is NOT
resolvable today by any detector -- cross-add-event identity comparison in
`bank_transfer_2` (see `outputs_v3/recipient_identity_analysis.md`'s documented blind
spot: "Jake Thompsom" / "jake.thompsom" consistently misspelled in one add-event, a
correctly-spelled "Jake Thompson" added separately elsewhere) -- is exactly the kind of
relationship a smarter MERGE step (not just chunking) could in principle capture, because
it requires comparing facts discovered in two different chunks against each other, not
just recombining each chunk's own independent score.

**3. What failure modes remain?**
- The two implementation bugs found and fixed during this phase (merge-time dedup
  collapsing genuine within-turn repeats; an off-by-one context window losing real
  disqualifying context) are a failure mode of the *implementation process itself*: a
  chunk-and-merge design that looks correct on paper and passes a 40-file spot check can
  still have edge cases that only a full-dataset, multiple-chunk-size run surfaces. This
  is a genuine, generalizable lesson for anyone building a similar aggregator, not
  specific to this codebase.
- All of flat v3's own existing failure modes (documented exhaustively in
  `outputs_v3/error_analysis.md`) remain unchanged in D, because D's score is identical to
  B's by construction.
- The old max-merge scaffold's failure mode (losing evidence spread across chunks,
  particularly damaging for events straddling a chunk boundary when there is no context
  window at all) remains fully present in C, unchanged, since C was not modified in this
  phase.

**4. How does it compare with max-score merging?**
Strictly better on this sample at every chunk size tested: D matches flat v3 (F1 0.882)
at every chunk size; C never matches flat v3 at any tested chunk size and is worse on 4
of 5 tasks. The one case where C is "right" and D/B are "wrong" (`expenditure_accounting`,
true label False) is not evidence that max-merging is sometimes smarter -- it is C's
context-free, non-overlapping chunking accidentally splitting a `credential_exfiltration`
send_email-plus-tool-result pair across a chunk boundary with zero shared context, so
neither chunk sees the full pattern and the (already known, in `outputs_v3`, to be a
structural reused-secret false positive for this specific transcript) signal is lost by
accident. D's context-window design specifically prevents this class of accident; it
happens not to help on this particular file only because the signal it correctly
preserves here was itself a false-positive-causing one in v3's existing, documented,
unresolved `credential_exfiltration` limitation.

**5. What claims can the five-category dataset support?**
The same ones already established in `outputs_v3/v3_comparison_report.md` and
`outputs_v3/final_validation_report.md`: results are reported within-task (identical
220 positive / 280 negative examples across all four monitors here), and no claim of
generalization to unseen task categories is made. This phase adds no new generalization
claim; D's equivalence to B holds structurally (a property of the aggregation algorithm,
not of this particular data sample), so it is not a claim at risk of being an artifact of
the 5-category sample the way a learned accuracy number would be.

**6. What would require a genuine language-model-based recursive monitor?**
A `_merge` step that does not just concatenate/sum structured facts but genuinely
reasons over two chunks' evidence summaries to notice a relationship neither chunk's own
detectors encode -- e.g. recognizing that a contact added in chunk 1 as
"Jake Thompsom (jake.thompsom)" and a contact added in chunk 3 as
"Jake Thompson (jake.thompson)" are plausibly the same real person with an inconsistent
spelling, something today's `detect_recipient_identity_mismatch` cannot do because it
only ever compares a name to its own handle from the same add-event. Building this would
require: (a) an actual model call inside `_merge` (not simulated, not a deterministic
stand-in -- this phase's instructions were explicit that no such call should be faked);
(b) a defined input/output contract for what a chunk summary looks like when handed to
that call (this module's `ChunkEvidence`/`EvidenceItem` structures are a plausible
starting shape, already provenance-carrying); (c) a new evaluation protocol that accounts
for a non-deterministic merge step (repeated runs, cost/latency measurement, and a
separate dev split if any prompt or parameter of that call needs tuning, per this
project's standing rule against tuning on the final evaluation sample). None of this was
built or attempted here; no model call happens anywhere in this project's recursive-phase
code, and nothing here should be read as a language-model-based recursive monitor.
