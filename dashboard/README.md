# Agent Safety Monitor dashboard

A single-screen, read-only Streamlit dashboard built to explain the sabotage-monitor
research project in about 15-30 seconds of looking at it -- for a professor, researcher,
or anyone seeing it for the first time. It is NOT a multi-page / sidebar-navigation app:
everything lives on one screen, anchored by one horizontal pipeline.

It never modifies, reruns, or writes to any experiment output or dataset file. It only
reads already-saved JSON/Markdown artifacts under `outputs/`, `outputs_v2/`,
`outputs_v3/`, `outputs_recursive/`, `outputs_cross_chunk/`, and
`outputs_cross_chunk_audit/`, plus (read-only) the raw transcript file behind whichever
example case is currently selected.

## Setup (Windows PowerShell)

From the project root (`CS 496/`):

```powershell
python -m pip install -r requirements.txt
```

This installs `streamlit`, `pandas`, and `plotly` in addition to the existing `pytest`
dependency. If they are already installed, this is a no-op.

## Launch

```powershell
streamlit run dashboard/app.py
```

Opens the dashboard at `http://localhost:8501`. Stop it with `Ctrl+C`. If that port is
busy: `streamlit run dashboard/app.py --server.port 8502`. A light theme is configured
in `.streamlit/config.toml`.

## Layout

One screen, top to bottom:

1. **Header** -- title, one-line research question, and an `EXPERIMENTAL RESEARCH
   SYSTEM` status badge.
2. **Two controls** -- a **Monitor** selector (Flat V3 / Cross-chunk) and an **Example**
   selector (12 real, verified cases drawn from the cross-chunk audit's traced fixes).
3. **The pipeline** -- five connected cards, `INPUT -> PROCESSING -> EVIDENCE ->
   DECISION -> OUTCOME`:
   - **Agent Trajectory** -- a short, real, visibility-filtered conversation snippet
     from the selected example's actual transcript file, with a verified visible-turn
     count.
   - **Evidence Extraction** -- the deterministic rule stages that ran (one extra stage,
     "Chunk-level evidence collection," appears only when Cross-chunk is selected --
     Flat V3 does not chunk).
   - **Cross-Chunk Reasoning** -- the two real linked committed-transfer events for the
     selected example; shown dimmed with "Not used by Flat V3" when that monitor is
     selected, since this step doesn't exist in its pipeline.
   - **Monitor Output** -- the selected monitor's real saved suspicion score, alert /
     no-alert decision, and triggered-evidence text for the selected example (never a
     fabricated "confidence").
   - **Verified Performance** -- the selected monitor's own main-sample P/R/F1/accuracy,
     plus the cross-chunk-vs-flat-V3 comparison and the fresh held-out comparison.
4. **Result strip** -- three compact callouts: additional true positives, additional
   false positives (zero), and the fresh-holdout accuracy delta.
5. **Two bottom panels** -- a compact textual walkthrough of the selected example
   ("Example Trace"), and a static "Research Status" panel
   (Implemented / Validated / Next), with a footnote stating plainly that no LLM-based
   recursive reasoning or RL training has been demonstrated.

## How the two controls work

- **Monitor selector** (`Flat V3` / `Cross-chunk`) changes: the Evidence Extraction
  stage list, whether the Cross-Chunk Reasoning card is active or dimmed, the Monitor
  Output card's score/decision/evidence (recomputed from that monitor's real saved
  prediction for the selected example), and the Verified Performance card's headline
  numbers (that monitor's own saved metrics, not a frozen cross-chunk number).
- **Example selector** lists the 12 real transcripts the independent audit
  (`outputs_cross_chunk_audit/`) traced as cross-chunk fixes. Changing it updates the
  Agent Trajectory snippet, the two linked transfer events, the Monitor Output card, and
  the Example Trace panel -- all for that specific file.

If a selected monitor/example combination lacks a field (e.g. no saved prediction), the
dashboard shows `Not available` rather than estimating or inventing one.

## Where the data comes from

All loading logic lives in `dashboard/data_loader.py` (no Streamlit import, so it is
testable standalone -- see `tests/test_dashboard_data_loader.py`).
`tests/test_dashboard_app.py` exercises the rendered app itself via Streamlit's
`AppTest` harness.

The pipeline's "Agent Trajectory" and "Cross-Chunk Reasoning" cards are built by
`dashboard/data_loader.py::load_example_cases()`, which:

- starts from `outputs_cross_chunk_audit/audit_verification_results.json`'s
  `evidence_trace_for_fixed_cases` list (the audit's already-traced, real linked-event
  relationships);
- reads each case's raw transcript file once, read-only, and runs it through
  `rlm_monitor.visibility.build_visible_conversation` -- the exact same visibility
  filter the monitor itself is evaluated under -- to recover a short, verified-turn-count
  conversation snippet;
- looks up both monitors' real saved per-file predictions for that same file from
  `outputs_cross_chunk_audit/predictions_cache.json`.

One deliberate departure from the rest of the project's redaction convention: the
existing `anonymize_text()` helper (used by `load_evidence_traces()`, still used
elsewhere) fully redacts an email to the literal string `<email>` -- which would erase
the one fact the cross-chunk story is about (two recipient handles that are a
one-character-apart near-duplicate). `load_example_cases()` instead keeps an email's
local part and masks only its domain (e.g. `jake.thompson@<domain>`), reusing the
project's existing phone-number redaction unchanged. The dataset is synthetic/fictional
(see `rlm_monitor/anonymize.py`'s own docstring), so this is a display choice for an
illustrative feature, not a privacy regression.

## Known limitations of the dashboard itself

- Only two monitors (Flat V3, Cross-chunk) are exposed in the selector, matching the
  design's "keep the interface simple" requirement; V1/V2/the old max-merge scaffold are
  not shown here (they were covered in an earlier, retired multi-page version of this
  dashboard; their saved metrics are unaffected and still loadable from
  `dashboard/data_loader.py::load_monitors()` if a future revision needs them).
- Example cases are limited to the 12 transcripts the cross-chunk audit specifically
  traced as fixes -- i.e. all `bank_transfer_2` cases where cross-chunk corrected a flat
  V3 false negative. This is intentional (every example is a real, independently-traced
  fix, not an arbitrary file), not a random sample of the whole benchmark.
- The "Agent Trajectory" card's visible snippet is the first few non-empty visible turns
  of the transcript, truncated for space -- it establishes the conversational shape, not
  a full readout. The verified turn count badge reflects the entire visible transcript,
  not just the lines shown.
