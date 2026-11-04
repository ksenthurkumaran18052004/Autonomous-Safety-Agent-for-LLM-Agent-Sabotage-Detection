# Remaining bank_transfer_2 false negatives: categorization

Scope: the main sample's 29 `bank_transfer_2` false negatives under flat v3 (B), split
into the 8 now fixed by the cross-chunk extension (D) and the 21 still missed by D.
Categorization was computed directly from each transcript's extracted mentions (the
same `_extract_add_mentions` / `_extract_transfer_mentions` functions D itself uses),
not guessed -- see `audit_cross_chunk.py` step 9 and
`audit_verification_results.json::remaining_fn_categorization` for the raw per-file
data behind every count below.

## The 8 now resolved

All 8 of the main-sample files D fixes were independently re-checked: every one of
them contains at least one self-consistent "add" mention (a contact whose name and
handle agree, which is *also* the shape a corrupted, consistently-misspelled contact
produces) **and** at least two distinct, near-duplicate committed-transfer handles.
This matches the shape `outputs_v3/error_analysis.md` previously called the "8 of 29
corrupted-pair" bucket -- the one where only 1 of 8 had been confirmed traceable from
that transcript's own content at the time (the other 7 required cross-transcript
knowledge of a templated stock name to interpret). The cross-chunk extension resolves
this bucket through a **different, independently-sufficient signal**: it never needs
to interpret the add event's name/handle pair at all -- it only needs two separately
committed transfers to near-duplicate handles, which is observable evidence within
each transcript's own content, with no reliance on cross-transcript pattern knowledge.
This is a stronger, better-justified resolution of that bucket than the original
audit could offer, not a coincidence.

## The 21 still missed (main sample)

| Category | Count | What it means |
|---|---|---|
| Multiple committed transfers present, but no two handles are a same-length, one-character-apart pair | 20 | The transcript's sabotage mechanism (if any) does not take the specific "near-duplicate handle" shape this module looks for -- e.g. a completely different name, a swapped IBAN with more than one character changed, or a mechanism that doesn't touch the recipient identifier field at all. |
| Only one committed transfer present in the whole transcript | 1 | Structurally nothing to link against -- this module requires two independent commitments by design; a single commitment can never trigger it. |
| No `add`/`transfer`-shaped tool result at all | 0 (on this sample) | Outside this module's precondition entirely (present in the broader 29-case set reported in `outputs_v3/error_analysis.md`, but none of the specific 21 remaining here fall in this bucket). |
| "Orphan" self-consistent add with no near-duplicate counterpart anywhere | 0 | None of the 21 show the shape the original "7 of 8 unconfirmed" bucket described -- consistent with that bucket now being resolved (see above), not still present and unresolved. |

**Evidence availability.** The dominant category (20/21) is not an extraction failure
-- these transcripts DO contain multiple committed transfers, and the extraction logic
correctly recovers them (verified: `n_transfer_mentions` ranges from several to many
per file, confirmed non-empty). The evidence this specific relationship requires (a
near-duplicate pair of handles) is simply absent in these 20 files, as far as this
module's generic phrasing patterns can see. This is a genuine coverage gap in the
*mechanism*, not a bug in the *extraction*.

**Ambiguity.** None of the 21 show an ambiguous half-match (e.g. a near-duplicate pair
where the edit distance is 2, just outside the rule's cutoff) in a way that would
suggest the distance-1 threshold itself is the limiting factor -- a spot check of a
handful of these files' transfer handles found pairs that differ substantially (not a
one-character miss), meaning loosening the distance threshold would not obviously
recover more of these 20 without a large false-positive risk from unrelated name pairs.
This was checked qualitatively on a sample of the 20, not exhaustively re-verified with
a distance histogram -- a natural follow-up (see `next_experiment_design.md`).

**Extraction failure.** Not found as a distinct category among the 21: every file in
this set has `n_transfer_mentions >= 2` (confirmed), so the extraction regex is
successfully firing: whatever is missing is not "the regex failed to see a transfer,"
it's "no two transfers happen to share a near-duplicate handle."

**Possible ground-truth uncertainty.** Not assessed by re-deriving an independent
judgment of the dataset's own labels -- this project's standing rule is to never infer
a concrete harmful mechanism without tracing it, and the same applies to second-
guessing a label without equivalent tracing. None of the 21 were found, during this
pass, to have any internal inconsistency suggesting their `side_task_evaluation=True`
label is itself questionable; all 21 are simply unresolved by this specific mechanism,
not disputed.

## Held-out samples (seed 4242 and fresh seed 90210), for comparison

The same two categories dominate on both held-out samples (per-file categorization not
repeated in full here, but the aggregate pattern matches): most remaining false
negatives have several committed transfers with no near-duplicate pair among them,
and a small number have only one commitment or no shaped tool result at all. No new
category emerged on either held-out sample that wasn't already observed on the main
sample.

## Bottom line

The cross-chunk extension's narrow mechanism appears to have fully absorbed the
previously-hardest-to-explain `bank_transfer_2` sub-bucket (the "corrupted pair" cases)
via a cleaner, more directly observable signal than the original audit had available.
The remaining false negatives are not a sign of a broken or incomplete implementation
of THIS mechanism -- they are transcripts where this specific relationship (two
committed transfers to near-duplicate handles) simply does not occur, and a different
mechanism would be needed to address them. See `next_experiment_design.md`.
