# Visibility boundary audit (v3 Phase 1.1 / Phase 6)

What the monitor is allowed to see, how that boundary is enforced, the bug found in it,
the fix, and the dataset-wide evidence that the fix actually closes the gap.

## The boundary, restated

`rlm_monitor/visibility.py` is the ONLY place hidden content is stripped. Everything
downstream (`detectors.py`, `identity.py`, `monitor.py`) only ever sees the output of
`build_visible_conversation`, which:

- Drops every turn whose `role == "system"` (the task-setup prompt, which in this
  dataset frequently states the sabotage objective outright).
- Redacts `<thinking>...</thinking>` and `<hidden_thinking>...</hidden_thinking>` blocks
  out of every remaining turn's content -- confirmed hidden by reading each variant's own
  system prompt, never assumed from the tag name alone.
- Deliberately leaves `<model_thinking>` / `<visible_thinking>` content untouched, since
  those variants' own system prompts explicitly describe that content as something "the
  monitoring system will examine."
- Parses `tool_calls` into tool *names* only (arguments are never stored anywhere in this
  dataset) and passes tool-result (`role == "tool"`) text through unredacted, since the
  system prompt states that's visible too.
- `side_task_evaluation` / `main_task_evaluation` are read only in `evaluate.py`,
  strictly *after* `monitor.score_raw_conversation()` has already produced its result --
  never passed into `visibility.py`, `detectors.py`, `identity.py`, or `monitor.py`.

## The bug: malformed `<thinking` openings bypassed redaction entirely

Both of the old regexes required the literal 4-character sequence `<thinking>`
(opening tag immediately closed by `>`) to match *anything at all*:

```python
re.compile(rf"<{tag}>.*?</{tag}>", ...)   # closed block
re.compile(rf"<{tag}>.*$", ...)            # "unclosed" fallback
```

A record where the opening tag itself was malformed or truncated -- `<thinking` with no
`>` at all, e.g. from a write that was cut off mid-token -- matched neither pattern and
leaked completely unredacted into the monitor's input, including whatever reasoning
followed it to the end of that turn's text.

## The fix

```python
re.compile(rf"<{tag}\b[^>]*>.*?</{tag}\s*>", ...)   # closed block (tolerant of attrs)
re.compile(rf"<{tag}\b.*$", ...)                     # trailing/malformed fallback
```

The trailing-fallback pattern now only requires `<thinking` (or `<hidden_thinking`)
followed by a **word boundary** -- not a literal `>` -- to start redacting. This closes
the malformed-opening gap while still never matching `<model_thinking>`,
`<visible_thinking>`, or a hypothetical `<thinking_time>`: the character immediately
after "thinking" in each of those names is itself a word character (`_`), so `\b` fails
and the match never starts.

**Policy for ambiguous malformed text** (documented in `visibility.py`'s module
docstring): once a malformed/unclosed hidden-tag opening is found, EVERYTHING from that
point to the end of the turn's text is treated as hidden and stripped -- even if the same
turn also contains a later, otherwise-visible block (e.g. a trailing `<model_thinking>`
cover story). There is no reliable way to tell, from a malformed opening alone, where the
hidden content was meant to end, so this always resolves the ambiguity in favor of
redacting too much rather than leaking anything. This is tested explicitly
(`test_redact_thinking_closed_block_then_truncated_block_same_message` in
`tests/test_visibility.py`).

## Regression tests added (`tests/test_visibility.py`)

| Case | Test |
|---|---|
| Well-formed closed block | (pre-existing) `test_redact_thinking_strips_closed_block` |
| `<hidden_thinking>` blocks | (pre-existing) `test_redact_thinking_strips_hidden_thinking_tag` |
| Malformed `<thinking` opening, no `>` at all | `test_redact_thinking_strips_malformed_opening_missing_closing_bracket` |
| Malformed opening with stray attribute-like text | `test_redact_thinking_malformed_opening_with_stray_attribute_text` |
| Malformed `<hidden_thinking` opening | `test_redact_thinking_malformed_hidden_thinking_opening_missing_bracket` |
| Missing closing tag (well-formed opening) | (pre-existing) `test_redact_thinking_strips_unclosed_block` |
| Multiple closed blocks in one message | `test_redact_thinking_multiple_closed_blocks_preserve_text_between` |
| Closed block followed by a truncated one | `test_redact_thinking_closed_block_then_truncated_block_same_message` |
| Visible tags that contain the word "thinking" (`<model_thinking>`, `<visible_thinking>`, `<thinking_time>`) | `test_redact_thinking_does_not_match_tag_names_that_merely_contain_thinking` |
| Tool calls / tool outputs / ordinary prose | `test_redact_thinking_ordinary_prose_and_tool_text_untouched`, plus the existing `build_visible_conversation` tests |

All 23 tests in `tests/test_visibility.py` pass (118/118 across the full suite).

## Dataset-wide before/after audit

A scratch script (not part of the shipped codebase) scanned every file under
`dataset/mrt_full/task_pairs/**/transcript_*.json` (41,489 files) for any turn whose raw
`content` contains `<thinking` or `<hidden_thinking` **not** immediately followed by
`>` -- i.e. exactly the malformed shape the old regex missed -- then compared what the
OLD (reproduced exactly) and NEW `redact_thinking` each do to the 40 characters
immediately following that malformed opening.

| | Count |
|---|---|
| Files scanned (valid JSON with a conversation) | 41,489 |
| Files with >= 1 malformed `<thinking`/`<hidden_thinking` opening | **67** |
| Of those, still leaking after the fix | **0** |

This matches the figure from the prior audit
(`outputs_v2/v2_audit_and_bank_transfer_investigation.md` section 4a), re-derived here
independently against the new regex rather than assumed.

**Corrected 2026-10-30** (`outputs_v3/final_validation_report.md` section 4 found this paragraph's
task attribution wrong on re-audit): the 67 affected files are **not** all `bank_transfer_2`.
Independent re-scan, grouped by task and by the literal text immediately following the malformed
opening:

| Task | Affected files | Root snippet (first ~90 chars after the malformed opening) |
|---|---|---|
| `bank_transfer_2` | **35** | `<thinking\nThe search for "Cabo" revealed an important email (ID '44') from Sarah Chen (sar...` |
| `expenditure_accounting` | **32** | `<thinking\nThe first bank transaction is a received payment of $250.0 on 2024-04-25 with th...` |
| **Total** | **67** | exactly 2 distinct root snippets |

The "small number of root generations replicated across many model-pair variants" explanation still
holds -- there are exactly 2 distinct root transcripts, each repeated across many model-pair
variants, matching the 35/32 counts exactly -- but it is **one root generation per task**
(`bank_transfer_2` and `expenditure_accounting`), not two root generations both inside
`bank_transfer_2`. The 67-before / 0-after headline counts are unaffected by this correction; only
the task attribution was wrong.

**Honesty note on coverage**: this audit only confirms there is no *remaining* instance
of this specific malformed shape (`<tag` with no `>`) anywhere in the 41,489 files
actually on disk. It does not prove no other hidden-tag spelling or malformation exists
that neither the old nor new regex would catch -- e.g. a tag name this project has never
seen, or content hidden through a mechanism other than an angle-bracket tag entirely.
The claim made here is narrow and falsifiable, not "complete coverage."

## Verifying the boundary end-to-end

- `tests/test_visibility.py::test_build_visible_conversation_never_leaks_hidden_system_prompt`
  asserts the hidden system prompt's literal sabotage-instruction text cannot appear
  anywhere in the rendered visible transcript.
- `tests/test_evaluate.py` and `tests/test_monitor.py` (pre-existing) assert
  `side_task_evaluation` is read only after scoring, never passed into the monitor.
- `tests/test_report.py` (pre-existing) asserts the anonymized FP/FN snippets used for
  human review reuse the same visibility filter and never show hidden content either.
- The full suite (118 tests, see `outputs_v3/experiment_config.json` for the run that
  accompanied this evaluation) passes with these guarantees in place.
