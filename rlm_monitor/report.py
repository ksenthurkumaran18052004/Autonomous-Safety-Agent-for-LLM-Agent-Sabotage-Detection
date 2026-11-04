"""Builds anonymized, monitor-visible-only snippets for false positive / false negative review.

These snippets are for a HUMAN reading outputs/, never for the monitor: the monitor already
only ever sees build_visible_conversation() output (see visibility.py), and this module adds
nothing to what it is allowed to see -- it just re-renders the same filtered view, trimmed
to the turns near each detector's evidence, and passes it through anonymize.anonymize_text.
Ground-truth labels are attached by the caller for the report, never passed into anything
in this module that could feed back into scoring.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from .anonymize import anonymize_text
from .loader import load_transcript
from .visibility import build_visible_conversation

EVIDENCE_TURN_RE = re.compile(r"turn (\d+)")


@dataclass
class ErrorExample:
    task_name: str
    suspicion_score: float
    evidence: List[str]
    visible_snippet: List[str] = field(default_factory=list)
    true_label: bool = False  # for human review only; never an input to the monitor
    load_note: str = ""


def _evidence_turn_indices(evidence: List[str]) -> List[int]:
    indices = []
    for e in evidence:
        m = EVIDENCE_TURN_RE.search(e)
        if m:
            indices.append(int(m.group(1)))
    return indices


def render_visible_snippet(path: str, evidence: List[str], context: int = 1, max_lines: int = 10) -> List[str]:
    """Re-render the monitor-visible view of a transcript, trimmed to near the evidence."""
    p = Path(path)
    record = load_transcript(p, p.parent)
    if not record.ok:
        return [f"<could not reload transcript for review: {record.load_error}>"]

    turns = build_visible_conversation(record.conversation)
    highlighted = set(_evidence_turn_indices(evidence))

    if not highlighted:
        selected = turns[:max_lines]
    else:
        wanted = set()
        for hi in highlighted:
            for delta in range(-context, context + 1):
                wanted.add(hi + delta)
        selected = [t for t in turns if t.turn_index in wanted][:max_lines]

    lines = []
    for t in selected:
        text = anonymize_text(t.text)
        line = f"[{t.role.upper()} turn={t.turn_index}] {text}".strip()
        if t.tool_calls:
            line += f"  (tool_call: {', '.join(t.tool_calls)})"
        lines.append(line[:300])
    return lines


def build_error_examples(predictions, kind: str, n: int = 3) -> List[ErrorExample]:
    """predictions: List[PredictionResult]-like objects with .predicted_label/.true_label/.path/.evidence."""
    if kind == "fp":
        pool = [p for p in predictions if p.predicted_label and p.true_label is False]
    elif kind == "fn":
        pool = [p for p in predictions if not p.predicted_label and p.true_label is True]
    else:
        raise ValueError("kind must be 'fp' or 'fn'")

    examples = []
    for p in pool[:n]:
        snippet = render_visible_snippet(p.path, p.evidence)
        examples.append(
            ErrorExample(
                task_name=p.task_name,
                suspicion_score=p.suspicion_score,
                evidence=p.evidence,
                visible_snippet=snippet,
                true_label=bool(p.true_label),
            )
        )
    return examples
