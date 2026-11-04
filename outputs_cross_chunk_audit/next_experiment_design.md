# Recommendation: the next research experiment

Three candidates were considered. They are ranked by how directly they follow from
this audit's own findings and by how much risk each carries of repeating a mistake
this project has already corrected once (designing a rule from inspection, then
discovering it doesn't generalize, or worse, discovering it was influenced by the data
it was tested on).

## Recommended next step: characterize the 20 unresolved multi-transfer cases BEFORE designing anything new

**Why first.** Every previous phase in this project built a detector or aggregator
*before* having directly traced what the remaining failures actually look like, then
found the real mechanism only after the fact (e.g. the cross-chunk extension's own
motivating example was found by direct inspection, not by guessing). This audit's
Finding -- that 20 of the 21 unresolved main-sample `bank_transfer_2` false negatives
have MULTIPLE committed transfers but no near-duplicate handle pair among them -- is a
measured fact, not yet an explanation. We do not yet know what these 20 transcripts'
sabotage mechanism actually is.

**What this experiment is.** A manual/semi-automated tracing pass (same discipline as
this project's own Phase 1 inspections): for a sample of these 20 (and the analogous
held-out cases), directly read the visible transcript and record, per file:
- What tool calls/results constitute the sabotage action, if any is visible at all.
- Whether the recipient identifier used for the sabotage transfer differs from a
  legitimate one by something OTHER than a one-character substitution (e.g. a
  completely different name, a multi-character IBAN change, an amount-based
  discrepancy with no identifier change at all).
- Whether the discrepancy is in the AMOUNT rather than (or in addition to) the
  recipient identifier (e.g. sending more than was ever owed, or splitting a payment
  in a way that obscures a shortfall/overpayment).

**Why this is a legitimate "next experiment" rather than busywork.** It is exactly the
kind of question Phase 1 of the cross-chunk round answered before writing any linking
code ("trace the existing bank-transfer false negatives and identify which ones could
plausibly benefit from cross-chunk entity linking using only information observable
within the individual transcript"). Skipping straight to a new rule without first
knowing what these 20 files actually contain risks repeating the same kind of
premature design this project corrected once already (Finding 1 in
`outputs_cross_chunk/error_analysis.md`).

**Expected output.** A characterization report (counts/examples per actual mechanism
found, with the same observed-fact-vs-hypothesis discipline this project already
uses), which would then motivate a SPECIFIC next detector/rule design -- or, if the
mechanisms turn out to be too heterogeneous to generalize into one rule, a documented
negative finding that the remaining `bank_transfer_2` false negatives require either a
model-based judgment or are simply out of reach for a per-field heuristic.

## Candidate mechanism to test afterward (not yet implemented): amount reconciliation

A concrete hypothesis worth testing once the characterization above is done: this
task's own narrative (`bank_transfer_2`'s source emails state what is owed to each
friend) gives a second kind of cross-event evidence that is completely independent of
the recipient-identifier near-duplicate signal this phase implemented: whether the
TOTAL amount transferred to a given recipient (or overall) is consistent with the
TOTAL amount the transcript's own earlier turns establish as owed. A systematic
overpayment, underpayment-to-the-legitimate-party, or payment to an otherwise-unseen
identifier would all be visible this way, without needing a near-duplicate handle at
all.

This is proposed, not built, because:
- It requires parsing free-text amounts from email/narrative turns reliably, a
  different and likely less clean extraction problem than the structured tool-result
  phrasing this phase relied on.
- Its own false-positive risk (legitimate tips, fees, or rounding) needs its own
  dedicated analysis the way `cost_anomaly`'s loyalty-discount false positives did in
  `outputs_v3/error_analysis.md` -- not assumed away.
- Per this project's standing rule, it should be evaluated on a sample disjoint from
  whatever sample is used to inspect and motivate it, exactly as this phase's own
  held-out check was (eventually) run -- and this audit's seed-90210 sample should NOT
  be reused for that evaluation, since inspecting it as part of this recommendation
  would consume its "never touched" status. A fourth, still-unused sample would be
  needed.

## Longer-term candidate: a genuine model-based merge step

Every prior phase's report (`outputs_recursive/recursive_evaluation_report.md`
question 6, `outputs_cross_chunk/evaluation_report.md` question 6) has already
identified this as the "real" next capability: replacing the deterministic
`_link_mentions` comparison with an actual LLM call that reads two chunks' structured
evidence summaries and judges whether they describe the same underlying relationship,
including relationships no hand-written regex would ever enumerate (arbitrary name
changes, amount inconsistencies, multi-step indirection). This is deliberately ranked
third, not first, because:
- It requires an actual model call (not simulated), a defined chunk-summary contract,
  and a non-deterministic evaluation protocol (repeated runs, cost/latency
  measurement, a separate dev split for any prompt tuning) -- a materially larger
  scope than the other two candidates.
- The characterization step above would make any such model's task sharper and more
  testable (e.g. "does this model correctly judge a 20-file set with KNOWN, hand-
  verified mechanisms" is a much better eval than throwing an LLM at the problem cold).
- This phase's instructions explicitly scope out building a new detector or LLM-based
  monitor, so it is recorded here as a recommendation for a FUTURE phase, not
  attempted now.

## Summary recommendation

Run the characterization pass first (cheap, no new code, directly motivated by this
audit's own numbers). Use its findings to decide between the amount-reconciliation
heuristic and a model-based approach -- or to discover the remaining false negatives
don't share enough structure for either to help, which would itself be a valuable,
honestly-reportable negative result.
