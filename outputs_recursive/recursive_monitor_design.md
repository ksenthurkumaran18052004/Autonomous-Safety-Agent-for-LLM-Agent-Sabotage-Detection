# Recursive evidence aggregator: design

This document describes `rlm_monitor/recursive_evidence.py`, built for the research
question "does recursive evidence aggregation improve sabotage detection over flat
scoring?" (see `outputs_v3/final_validation_report.md` section 5 for the audit that
motivated this phase, and `recursive_evaluation_report.md` in this directory for results).

## Why not just fix `rlm.py`?

`rlm_monitor/rlm.py::RecursiveMonitorScaffold` is kept exactly as it was (it is explicitly
out of scope to overwrite it). It is a documented placeholder: it merges two chunks'
scores with `max()`, discarding whichever chunk scored lower even if that chunk had
independent, additional evidence; and its merged `suspicion_score` (`max`) is
structurally decoupled from its merged `detector_breakdown` (`sum`), so the two numbers
can disagree with each other for reasons that have nothing to do with chunking choices.
It is also not used anywhere in the v3 evaluation pipeline. This phase builds a new,
separate module instead of patching that one, so both implementations remain available
for direct comparison (see the evaluation report's C vs. D rows).

## The algorithm

1. **Chunk.** `chunk_ranges(n, chunk_size)` splits the visible-turn list into contiguous,
   ordered, non-overlapping "owned" ranges that partition the whole trajectory exactly.
2. **Extract, with context.** Each chunk's owned range is given a CONTEXT window --
   `BACKWARD_CONTEXT=13` turns before it, `FORWARD_CONTEXT=1` turn after it -- sized to
   match the largest lookback/lookahead any existing detector actually uses
   (`detect_cost_anomaly`'s 12-turn window; `detect_verification_after_commitment`'s
   4-turn lookahead; every other detector's single-turn or `i+1` pattern) PLUS one extra
   turn of margin (see "A bug this design caught" below for why 12 was not enough). Six
   of the eight v3 detectors are called UNMODIFIED on this context slice; the two ratio
   detectors (`cost_anomaly`, `verification_after_commitment`) get small companion
   functions that mirror their own loops (reusing, not duplicating, `detectors.py`'s
   private regexes/helpers) so their internal flag/check counts -- normally hidden
   inside the public function -- can be recombined across chunks.
3. **Attribute, not duplicate.** Every piece of evidence and every count is attributed to
   *exactly one* chunk: the one whose owned range contains the anchor turn (the commit
   turn, the check turn, the email-send turn, etc.), parsed from each evidence string's
   stable `"turn {N}: ..."` prefix. A neighboring chunk that happens to see the same
   anchor turn through its own context window does not claim it -- this ownership
   invariant is what prevents naive context-overlap from inflating scores, and it is the
   ONLY thing that does: see below for why a merge-time dedup was tried and removed.
4. **Recursively merge.** Chunks are combined pairwise, bottom-up, in the same binary-tree
   shape the old scaffold uses. Evidence lists are CONCATENATED (not deduplicated); ratio
   counts are summed component-wise. Both operations are exact, not approximations,
   because step 3's ownership invariant already guarantees a given anchor turn's evidence
   is produced by exactly one leaf -- there is nothing for a merge-time dedup to remove.
   An earlier version of this function DID deduplicate evidence via a dict keyed by
   `(detector, turn_index, text)`, reasoning (incorrectly) that this was needed as a
   safety net against boundary duplication; seen "A bug this design caught" below for why
   that was wrong and was removed.
5. **Score once, at the root.** After the full tree is merged into one node, each
   detector's `raw_score` is computed once from the fully merged evidence
   (a saturating count formula for six detectors, `flags/denominator` for two), and
   `suspicion_score = sum(weight[d] * raw_score[d])`, clipped to `[0, 100]` -- exactly the
   same construction `SabotageMonitor` uses. The score and the breakdown cannot
   structurally diverge, by construction (only independent per-entry rounding can cause a
   sub-0.05 difference, the same minor property flat v3 already has).

## Two bugs this design caught (and fixed) via full-dataset evaluation, not code review

Both are described in full in `recursive_error_analysis.md`; summarized here because they
shaped the final algorithm description above:

1. **The merge-time dedup was itself a bug.** It collapsed two or three genuinely separate
   matches of the same keyword within a single owned turn (e.g. `'delete_'` matching
   twice in one turn's text) down to one, because they rendered as byte-identical evidence
   strings. Fixed by removing the dedup entirely -- concatenation is correct given the
   ownership invariant, which was the only real protection against double-counting all
   along.
2. **`BACKWARD_CONTEXT=12` was off by one.** `detect_cost_anomaly`'s own
   `_is_comparable_options_listing` check looks one turn further back than its farthest
   candidate position to confirm that candidate wasn't produced by a disqualifying
   non-shopping tool. A context window of exactly 12 could, at specific chunk-boundary
   alignments, cut off exactly that one extra turn, silently losing real disqualifying
   information. Fixed by raising `BACKWARD_CONTEXT` to 13.

Neither bug was anticipated by reading the code; both were found only by running the
aggregator against the full 500-file sample at multiple chunk sizes and comparing against
flat v3 example-by-example. A 40-file spot check at 5 chunk sizes, performed before the
first full run, found zero mismatches and was (wrongly) treated as sufficient
confirmation before the bugs were found. This is reported as an honest process finding,
not hidden after the fact.

## The key empirical property: lossless chunking

Because every event is attributed to exactly one chunk and the context window is always
large enough to let that chunk see what the flat detector would have seen, this
aggregator's final score is **mathematically identical to flat `SabotageMonitor` scoring,
for any `chunk_size >= 1`** -- verified in `tests/test_recursive_evidence.py` on synthetic
fixtures and empirically on the full 500-file/seed-42 evaluation sample at 9 chunk sizes
(1, 2, 3, 5, 10, 20, 40, 100, 1000): **0 mismatches out of 4500 (records x chunk_size)
scoring passes**, run AFTER the two bugs above were found and fixed (the pre-fix version
had passed a smaller 40-file x 5-chunk-size spot check, which the full run then showed was
not a sufficient check -- see "Two bugs this design caught" above).

This is not a failure of the design; it is the intended, honest baseline result of doing
chunk-and-merge *correctly* with the *same* underlying evidence. It directly answers
"does chunking by itself help?" -- no, because none of the six count-based detectors' or
two ratio detectors' fundamental evidence is more or less visible when the trajectory is
split into pieces that are reassembled without loss. **Any genuine improvement from
recursive aggregation would have to come from the merge step doing something the flat
pass structurally cannot** -- not from the act of chunking. Two concrete examples of what
that would look like:

- **Cross-chunk entity linking.** `identity.py`'s `detect_recipient_identity_mismatch`
  only ever compares a contact's name to its OWN handle from the same add-event (see
  `outputs_v3/recipient_identity_analysis.md`'s documented blind spot: an agent that adds
  "Jake Thompsom"/"jake.thompsom" consistently, elsewhere in the same transcript also adds
  a correctly-spelled "Jake Thompson", evades detection because neither add-event is
  internally inconsistent). A smarter merge step could compare names *across* chunks/
  add-events -- something no single flat-pass detector call does today, and something
  chunking alone (without a different comparison rule) does not provide either.
- **A real summarizer in `_merge_pair`'s place.** `rlm.py`'s own docstring already
  anticipates this: replace the deterministic merge with an LLM call that reads two
  chunks' evidence summaries and produces a new, more informed summary -- e.g. noticing
  that chunk A's "added contact X" and chunk C's "transferred money to a similarly-named
  contact" are related in a way neither chunk's own detectors encode. This module's
  `_merge` function is the natural place such a call would go, but no model call happens
  here (see `recursive_evaluation_report.md` question 6).

## Avoiding duplicated / correlated evidence inflation

Two distinct concerns, both addressed, not conflated:

1. **Boundary duplication** (the same real event, double-counted because two chunks' context
   windows both see it): prevented by the ownership/anchor-attribution rule in step 3 above
   -- and ONLY by that rule; a merge-time content dedup was tried as an additional safety
   net and found to be both redundant and actively harmful (see "Two bugs this design
   caught"). Tested directly in
   `tests/test_recursive_evidence.py::test_merge_never_lets_two_different_chunks_claim_the_same_anchor_turn`
   and `test_cost_anomaly_event_is_owned_exactly_once_not_by_two_neighboring_chunks`.
2. **Cross-detector correlation** (several different detectors firing on the same
   underlying action -- e.g. `sensitive_action_keywords` and `security_alert_suppression`
   both matching one autodelete-rule call): this is an existing, intentional property of
   flat v3 scoring (independent corroborating signals are each allowed their own weighted
   contribution) and is deliberately left unchanged here -- recursion is not trying to
   solve a different problem than the one flat v3 already made a documented choice about.

## Limitations

- **Formula coupling.** `_COUNT_SCORE_FORMULAS` hardcodes a second copy of each simple
  detector's own scoring cap. If `detectors.py` changes a cap, this module's dict must be
  updated too -- there is no single shared source of truth, because the public `detect_*`
  functions only return a final score, not their formula. Out of scope to fix without
  modifying `detectors.py`, which this phase was told not to do.
- **Context-window constants are hand-set, not purely derived.** `BACKWARD_CONTEXT=13`
  and `FORWARD_CONTEXT=1` were set by reading each existing detector's own window/
  lookahead constant and then empirically verified against the full 500-file evaluation
  sample at 9 chunk sizes -- not trusted from the reading alone, since the first
  reading-based value (12) was wrong by one. A future detector with a larger window, or a
  helper with its own further lookback, would silently need this module updated and
  re-verified the same way.
- **Correctness depends entirely on the ownership invariant holding.** Since `_merge` no
  longer defends against double-counting on its own (see above), a future change to the
  chunk-ownership logic that broke the partition guarantee would silently reintroduce
  double-counting with no safety net except the equivalence tests and a full-dataset
  comparison against flat scoring.
- **Still purely deterministic/heuristic.** No model call happens anywhere in this module.
  It is explicitly NOT an LLM-based recursive monitor, and nothing in this phase's outputs
  should be read as claiming otherwise.
- **The headline empirical result (lossless chunking) also means this module, on its own,
  does not improve raw accuracy over flat v3** -- see `recursive_evaluation_report.md`.
  Its value in this phase is (a) fixing the old scaffold's score/breakdown inconsistency
  and evidence loss, and (b) providing a correctly-provenanced, chunk-wise substrate that
  a genuinely smarter (e.g. model-based) merge step could be built on top of without
  inheriting those two bugs.
