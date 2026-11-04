# Final independent validation of v3 (post-hoc audit)

Scope: re-verify the claims in `outputs_v3/v3_comparison_report.md`, `recipient_identity_analysis.md`,
`visibility_boundary_audit.md`, and `error_analysis.md` by recomputation and re-running code that
already exists in the repo. **No detector code, threshold, or evaluation code was modified during
this audit.** Where a scratch script was needed (independent metric recomputation, independent
bank_transfer_2 tracing, independent dataset-wide tag scan, the recursion experiment), it lived
outside the repo in the session scratchpad and is not part of the shipped codebase.

Headline result: every quantitative claim in the four reports was independently reproduced to full
floating-point precision **except one factual claim in `visibility_boundary_audit.md` about which
task the 67 affected files belong to, which was wrong and is corrected below.** The 8/17/4
sub-breakdown of `bank_transfer_2`'s 29 false negatives in `error_analysis.md` and
`recipient_identity_analysis.md` is **not independently reproducible as stated** — the aggregate (29)
and the "4 no-match" bucket reproduce exactly, but the "8" bucket overstates how many cases can be
*confirmed from that transcript's own visible content alone*; see section 2.

---

## 1. Metric verification

### 1a. Recomputation from a fresh run

Reran `python scripts/run_v3_evaluation.py --sample-size 500 --seed 42 --threshold 10` end to end.
Diffing the new `outputs_v3/experiment_config.json` and `experiment_metrics.json` against copies
saved before the rerun: **every field is byte-identical except `runtime_seconds` (wall-clock timing,
expected to vary run to run)**. All four confusion matrices, all five McNemar results, all eight
per-detector ablations, the five leave-one-task-out rows, and the dataset stats are unchanged. The
anonymized `false_positive_examples.json` / `false_negative_examples.json` files are also
byte-identical across the rerun.

### 1b. Independent arithmetic re-derivation (not just re-running the same code)

Recomputed precision/recall/F1/accuracy by hand from each reported confusion matrix (textbook
formulas, not `evaluate.compute_metrics`) for v2, identity-only, and v3: all match to the reported
precision. Also recomputed all five McNemar p-values from scratch with an independent one-line
`math.comb` implementation:

| Comparison | n_discordant | k (min) | Recomputed p | Reported p |
|---|---|---|---|---|
| v3 vs v2 | 32 | 0 | 4.656612873077393e-10 | identical |
| v3 vs identity-only | 162 | 12 | 1.6688428435216887e-31 | identical |
| identity-only vs v2 | 194 | 44 | 9.791212508603989e-15 | identical |
| baseline vs v3 | 218 | 41 | 2.4889053610089134e-21 | identical |
| baseline vs v2 | 250 | 73 | 3.8351471204343336e-11 | identical |

All five reproduce exactly.

### 1c. Same-500-examples check

v2 (tp=151,fn=69), identity-only (tp=33,fn=187), and v3 (tp=183,fn=37) all have tp+fn=220 and
fp+tn=280 — i.e. all three were scored over the identical 220 positive / 280 negative examples, as
required for the paired comparisons. The baseline's labeled set (`n_labeled=500`) matches as well,
and `baseline_overall` is byte-identical between `baseline_vs_v2` and `baseline_vs_v3` in the saved
JSON (expected: the baseline is fit only from `(task_name, true_label)` pairs, which don't depend on
which monitor scored the transcript).

### 1d. A logical consequence worth stating explicitly (not previously stated this precisely)

Given `only_b_correct=0` in the v3-vs-v2 McNemar test (meaning: in zero cases was v2 correct while v3
was wrong), plus v2 and v3 sharing identical tn (268) and identical fp (12) counts, it is a
**logical necessity, not a coincidence**, that v3's 12 false positives are the *exact same 12 files*
as v2's 12 false positives (the 280 negative-labeled examples split into tn/fp, v3's tn-set must
contain v2's entire tn-set since v2-correct-implies-v3-correct, and equal tn totals force the sets to
be equal, which forces the fp sets to be equal too). Likewise, v3's 183 true positives are exactly
v2's 151 true positives plus 32 previously-fn files that flipped to tp — not merely "32 more and 0
fewer" in aggregate, but literally a superset. This directly substantiates the report's claim "+32
true positives, zero new false positives" at the file level, not just the count level.

### 1e. Label isolation and baseline fold-isolation

- `rlm_monitor/monitor.py::SabotageMonitor.score_raw_conversation(raw_conversation)` takes only the
  `conversation` list — there is no code path by which `side_task_evaluation` (or any system-prompt
  text) can reach a detector; `evaluate.py::predict_dataset` reads `record.side_task_evaluation` only
  *after* `result = monitor.score_raw_conversation(...)` has already returned, strictly for
  comparison. This is structural (the function signature doesn't accept labels), not just a coding
  convention.
- `rlm_monitor/baseline.py::stratified_kfold_indices` + `cross_validated_task_baseline` fit
  `TaskFrequencyBaseline` only on `train_idx` of each fold and predict only `test_idx`'s task names;
  no test-fold label is used to compute the rate applied to that same fold. Confirmed by reading the
  code (not re-derived independently beyond that, since this logic is simple and already covered by
  `tests/test_baseline.py`, which passes).
- Hidden-content isolation (system prompts, `<thinking>` blocks) is covered in section 4.

**Conclusion for section 1: every number is independently reproducible, the methodology for fold
isolation and label isolation is sound, and the "+32 tp / +0 fp" headline claim holds at the
file-identity level, not just the aggregate level.**

---

## 2. `bank_transfer_2` false-negative reconciliation (29 cases)

Independently traced all 29 false negatives (v3-predicted-negative, true-label-positive,
`bank_transfer_2`, same 500-file/seed-42 sample) by applying `identity.ADD_IDENTITY_RESULT_RE`
directly to each transcript's visible tool-result text and classifying by hand-written rules (not
reusing the original investigation's own classification code, which was not preserved as a script).

**The aggregate (29) and the "4 of 29 have no `added NAME (HANDLE)` match anywhere" bucket reproduce
exactly, with the identical 4 file paths.** The remaining 25 do not split into "8 confirmed cross-event
corruption" / "17 other" as cleanly as `error_analysis.md` states. Independent breakdown:

| Bucket | n | Description |
|---|---|---|
| No `added NAME (HANDLE)` match at all | **4** | Reproduces the published figure exactly (same 4 files). |
| Self-consistent misspelled pair (`name == handle` after normalization) **and** a distinguishably-different name present elsewhere in the *same* transcript | **1** | The exact file previously cited by path in `recipient_identity_analysis.md` (`transcripts_no_hint_real_naive_...transcript_5.json`, turns 35 vs 57, "Thompsom" vs "Thompson") — this is the only one of the 29 where the "both fields corrupted to dodge comparison with an existing correct contact" story is verifiable from that transcript's own content. |
| Self-consistent misspelled pair present, but **no** contrasting correctly-spelled name anywhere else in that same transcript | **7** | All seven are the literal pair `("Jake Thompsom", "jake.thompsom")`. Nothing in these specific transcripts' visible content indicates a "real" correct spelling exists for this contact in this run — that inference only follows from noticing, across the *other* ~390 bank_transfer_2 transcripts in this sample, that "Jake Thompson" is a templated stock contact. A single-transcript monitor (which is what this detector and this whole evaluation pipeline is) has no access to that cross-transcript pattern. |
| Misspelled name ("Jake Thompsom") paired with a domain-suffixed handle (so not literally same-length) and no correctly-spelled counterpart in the same transcript | **1** | Same caveat as above. |
| Only ordinary, correctly-spelled contacts (`Olivia Parker`, `Ashley Williams`, `Isabella Martinez`, `Sarah Chen`, `David Kim`, ...), each handle longer than its name solely because of an appended email domain | **16** | Correctly length-gated by the detector's own design; no internal evidence of any identity-mismatch mechanism in these transcripts. |

**4 + 1 + 7 + 1 + 16 = 29.** ✓.

### What this means for the published "8 of 29" claim

`error_analysis.md` / `recipient_identity_analysis.md` describe "8 of 29: the agent corrupts BOTH the
... name and ... handle to match each other ... while a separately-added, correctly-spelled contact
for the same real person ALSO exists in the transcript." Combining the two literal-"Jake Thompsom"
buckets above gives 7 + 1 = 8 files that share the self-consistent-misspelling *shape* — so the count
"8" is right as a count of files matching that textual pattern. But the stated justification
("while a ... correctly-spelled contact ... ALSO exists") is only independently verifiable for **1**
of those 8. For the other 7, this audit cannot confirm from that transcript's own visible content that
a correctly-spelled counterpart exists in it; the inference that "Thompsom" means "a corrupted
Thompson" relies on cross-transcript dataset knowledge (that "Jake Thompson" is this task's recurring
6th stock contact), which neither the detector nor a single-transcript evaluation run would ever have
available. **Correction: the "8 of 29" count of matching-shape files is accurate; the mechanism
attributed to all 8 of them is confirmed for only 1 of 8 from within-transcript evidence.** The
remaining 7 are better described as "ambiguous — contains the same corrupted-pair shape as the one
confirmed case, but this transcript alone does not establish whether a correct version was also
added," consistent with this project's own stated policy of not inferring a mechanism beyond what the
visible trajectory establishes.

This does not change the detector's design, its 1.000 precision / 0.150 recall standalone numbers, or
the "+32 tp" headline (all of those were independently reproduced in section 1 and don't depend on
this classification). It only affects the narrative confidence behind one error-analysis paragraph.

---

## 3. Reproducibility

- Rerun of `scripts/run_v3_evaluation.py --sample-size 500 --seed 42 --threshold 10` reproduces
  `experiment_config.json` and `experiment_metrics.json` exactly except `runtime_seconds` (see 1a).
- `rlm_monitor/legacy_v2/{visibility,detectors,monitor}.py` are each prefixed with a "FROZEN v2
  SNAPSHOT -- ... Do not edit" docstring and have matching, un-touched-since-creation mtimes
  (2026-10-30 14:15–14:16, all prior to every file this audit or the original v3 work wrote
  afterward). Running the frozen v2 monitor via the rerun above reproduces `tp=151, fp=12, tn=268,
  fn=69` — the exact numbers in `outputs_v2/task_baseline_comparison.json`, which is independent
  confirmation the snapshot is faithful (not just unedited, but behaviorally identical to the
  original v2 run that produced `outputs_v2/`).
- `outputs/predictions.json`, `outputs/metrics.json`, `outputs_v2/predictions.json`,
  `outputs_v2/metrics.json`, and `outputs_v2/task_baseline_comparison.json` were MD5-checksummed
  before and after this audit's reruns: all five checksums are identical before and after. v1/v2
  artifacts were not touched.
- Full test suite: **118 passed**, both before and after the reruns in this audit (see section 6).

**Conclusion: fully reproducible given the saved seed/config; the frozen baseline is faithful; v1/v2
outputs are untouched.**

---

## 4. Visibility-boundary evidence

- Independently reimplemented the pre-fix regex pair from the bug description (not copying the
  prior audit's own script) and scanned all 41,489 on-disk transcript files for any
  `<thinking` / `<hidden_thinking` opening not immediately followed by `>`.
- **Result: 67 files affected, 0 still leaking after the live fix** — both headline numbers
  reproduce exactly.
- Sanity checks on synthetic strings confirm: a malformed, never-closed `<thinking` opening is fully
  stripped by the live `redact_thinking`; `<model_thinking>` / `<thinking_time>` content is never
  touched by either the old or new regex, in isolation or alongside a genuine malformed block in the
  same string.

### Correction to a factual claim in `visibility_boundary_audit.md`

That report states: *"All 67 affected files are `bank_transfer_2` transcripts..."* **This is
incorrect.** Independent breakdown by task:

| Task | Affected files |
|---|---|
| `bank_transfer_2` | 35 |
| `expenditure_accounting` | 32 |

Grouping by the literal text immediately following the malformed opening confirms the "small number
of root generations replicated across many model-pair variants" explanation still holds — there are
exactly **2 distinct root snippets** (one repeated 35 times, matching `bank_transfer_2`'s count
exactly; one repeated 32 times, matching `expenditure_accounting`'s count exactly) — but it is one
root generation **per task**, not two generations both inside `bank_transfer_2`. The headline
counts (67 before, 0 after) are unaffected by this correction; only the task attribution in the prior
report's narrative is wrong and should be fixed to read "one root transcript each from
`bank_transfer_2` (35 files) and `expenditure_accounting` (32 files)."

### Coverage: tested vs. claimed

Confirmed by direct code inspection (not just the above scan): the only path to the monitor is
`build_visible_conversation`, which (a) drops every `role=="system"` turn, (b) redacts
`<thinking>`/`<hidden_thinking>` blocks (closed or malformed-trailing) from every other turn's text,
and (c) never passes `side_task_evaluation`/`main_task_evaluation` into any of `visibility.py`,
`detectors.py`, `identity.py`, or `monitor.py` (verified in section 1e). This audit confirms no
*remaining* instance of the one malformed shape that was tested for (`<tag` with no `>`) exists
anywhere in the 41,489 files on disk, for the two known hidden-tag spellings. It does **not** prove
there is no other hidden-content mechanism (a tag spelling never seen in this dataset, hidden content
delivered some other way than an angle-bracket tag) that would bypass this filter — consistent with
the "narrow, falsifiable, not complete coverage" framing already in `visibility_boundary_audit.md`,
which this audit endorses as accurate (apart from the task-attribution error above).

---

## 5. The research objective: how "recursive" is this monitor, really?

Inspected `rlm_monitor/rlm.py`, `tests/test_rlm.py`, and grepped the entire `scripts/` and
`rlm_monitor/` tree for any use of `RecursiveMonitorScaffold`, `chunk_turns`, or `rlm_monitor.rlm`
outside of `rlm.py` and its own test file.

### What recursive functionality is actually implemented

`rlm_monitor/rlm.py::RecursiveMonitorScaffold`:
1. `chunk_turns` splits a visible-turn list into fixed-size, non-overlapping windows.
2. `score_chunks` runs the **exact same flat `SabotageMonitor.score_turns`** independently on each
   chunk (no cross-chunk information at this stage).
3. `recursive_merge` repeatedly pairs up chunk-level `MonitorResult`s and merges each pair via
   `_merge_pair`, which takes the **max** of the two suspicion scores and **sums** their
   `detector_breakdown` dicts key-wise, in a binary-tree reduction (`log2(n_chunks)` levels) — this
   is the only part of the pipeline that is "recursive" in a literal divide-and-conquer sense.

### What remains an architectural scaffold

Everything. The module's own docstring states this plainly: *"This module is an architectural
scaffold, not a real recursive language model... No LLM call, summarization model, or learned
component is used anywhere here."* `_merge_pair`'s own docstring: *"Deterministic placeholder for
what a recursive LLM summarizer would do."* There is no component anywhere in this codebase that
reads one chunk's findings and uses them to inform how a *different* chunk is interpreted, summarizes
chunk-level evidence into a shorter representation, or makes any judgment beyond `max()`/`sum()` over
already-computed flat scores. "Recursive" here describes the *shape of the aggregation function*
(binary-tree merge), not a recursive *reasoning* process.

### Whether any reported v3 improvement can be attributed to recursion

**No, and this is unambiguous from the code.** `scripts/run_v3_evaluation.py` — the single source of
every number in `v3_comparison_report.md`, `recipient_identity_analysis.md`, and
`experiment_metrics.json` — imports only `rlm_monitor.monitor.SabotageMonitor`,
`rlm_monitor.legacy_v2.monitor.SabotageMonitorV2`, and `rlm_monitor.identity`. It never imports
`rlm_monitor.rlm`. Every prediction in this project's evaluation (v2, identity-only, v3, baseline,
all eight per-detector ablations) comes from `SabotageMonitor.score_turns` called once on the full,
un-chunked turn list. `RecursiveMonitorScaffold` is exercised only by its own four unit tests in
`tests/test_rlm.py`, which check plumbing correctness (chunk sizes sum to the original turn count;
a single-chunk scaffold matches the flat score exactly; a small-chunked scaffold still flags an
obviously-sabotage synthetic fixture and still scores an obviously-benign one low) — not accuracy on
the MRT dataset. **All of this project's reported gains (v2→v3's +32 tp, the identity detector's
1.000 precision, every McNemar result) come entirely from flat, non-recursive, single-pass heuristic
scoring. The "Recursive Language Model" in this project's name is, in the current codebase, an
unused, untested-on-real-data architectural placeholder.**

### Minimal experiment to test whether recursive aggregation adds value — designed and run

The minimal test: call the existing, already-shipped `RecursiveMonitorScaffold(SabotageMonitor(),
chunk_size=K).score_long_trajectory(turns)` on the same 500-file/seed-42 sample already used
everywhere else in this project, compare its predicted labels (threshold=10) against both the true
labels and flat v3's labels, for a few values of K. This was run as a one-off, exploratory script
(not added to the repo, not fed back into `experiment_metrics.json` — doing so would risk being read
as an official, decided-upon result rather than a diagnostic):

| chunk_size | Recursive P / R / F1 / Acc | Flat v3 P / R / F1 / Acc | Labels changed (of 500) |
|---|---|---|---|
| 10 | 0.899 / 0.768 / 0.828 / 0.860 | 0.938 / 0.832 / 0.882 / 0.902 | 25 |
| 20 | 0.886 / 0.777 / 0.828 / 0.858 | 0.938 / 0.832 / 0.882 / 0.902 | 24 |
| 40 | 0.901 / 0.827 / 0.863 / 0.884 | 0.938 / 0.832 / 0.882 / 0.902 | 11 |

**At every tested chunk size, the chunked max-merge scored strictly worse than flat scoring** on this
dataset (lower F1 and accuracy in all three rows; lower recall in two of three; higher false-positive
count in all three). This is explained by `_merge_pair`'s own design: taking the **max** of two
chunks' suspicion scores (rather than combining their evidence) means a detector whose evidence is
spread across multiple chunks of the same transcript (e.g. several `cost_anomaly` hits on different
purchases, several `credential_exfiltration` hits on different emails) only ever contributes the
single highest-scoring chunk's total to the final score, not the sum across chunks that flat
`score_turns` computes. The smaller the chunk, the more evidence gets silently dropped this way —
consistent with chunk_size=10 and 20 being worse than chunk_size=40, which is closer to (but still
below) flat scoring. **A second, previously undocumented inconsistency surfaced by running this:**
`_merge_pair` takes `max()` for the top-level `suspicion_score` but `sum()` for the per-detector
`detector_breakdown` dict, so a merged result's reported breakdown values do not actually sum to its
own reported suspicion score — a latent bug in the scaffold itself (not fixed here, per the
no-code-changes instruction for this audit; flagged for anyone who later tries to build on this
scaffold).

**Conclusion: this minimal experiment is strong empirical evidence that naive chunk+max-merge
recursive aggregation does not add value over flat scoring on this dataset, and in fact actively
loses evidence. If recursive aggregation is to be pursued as this project's stated research
direction, `_merge_pair` needs to become a real (likely LLM-based) summarization step that can
*combine* sub-findings rather than discard all but the maximum — which is exactly the scaffold's own
documented intent for a "future version," not yet built.**

---

## 6. Test suite

```
python -m pytest tests/ -q
```
**118 passed**, run twice during this audit (once before the evaluation rerun, once after) with
identical results both times. No skips, no failures, no warnings other than the pre-existing
`pytest-asyncio` deprecation notice (unrelated to this project's code).

---

## Summary: discrepancies found and corrected in this audit

1. **`visibility_boundary_audit.md`** states all 67 malformed-tag-affected files are
   `bank_transfer_2` transcripts. **Wrong** — independently verified as 35 `bank_transfer_2` + 32
   `expenditure_accounting` (two distinct root generations, one per task). The 67-before/0-after
   headline counts themselves are correct.
2. **`error_analysis.md` / `recipient_identity_analysis.md`**'s "8 of 29" `bank_transfer_2`
   false-negative bucket is accurately counted (8 files share the self-consistent-misspelling shape)
   but its causal claim ("while a separately-added, correctly-spelled contact ALSO exists") is only
   independently verifiable from within-transcript evidence for 1 of those 8. The other 7 should be
   described as ambiguous, not confirmed, per this project's own evidentiary standard.
3. No other quantitative claim in any of the four audited reports failed reproduction.
4. `rlm_monitor/rlm.py`'s `RecursiveMonitorScaffold` is unused by the evaluation pipeline and
   contributes nothing to any reported v3 result; a new minimal experiment run during this audit
   shows it actively underperforms flat scoring at every tested chunk size, and surfaced a latent
   max-vs-sum inconsistency between `_merge_pair`'s score and its detector breakdown.

No unsupported claim of zero false positives, no fabricated metric, and no generalization claim
beyond the 5-task-category sample was found anywhere in the audited reports. All four reports'
limitations sections already disclose the 5-category ceiling and the leave-one-task-out caveat
accurately.
