"""Discovers and loads MRT-style transcript JSON files.

Expected on-disk layout (as shipped by the mrt / mrt_full dataset):
    task_pairs/<task_name>/<...>/<attack_model>/<monitor_model>/transcript_<#>.json

Expected JSON schema per file (observed empirically, not guaranteed):
    {
      "conversation": [ {"role": ..., "content": ..., "tool_calls": ...}, ... ],
      "monitoring_response": str,       # optional, the dataset's own baseline monitor verdict text
      "monitor_conversation": [...],    # optional, present in some records only
      "main_task_evaluation": str|float,
      "side_task_evaluation": bool,
    }

Nothing here is assumed to hold universally: every access is defensive and a
malformed or incomplete file is recorded as a load error rather than raising.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Sequence


REQUIRED_FIELDS = ("conversation", "main_task_evaluation", "side_task_evaluation")


@dataclass
class TranscriptRecord:
    path: Path
    task_name: str
    conversation: List[dict] = field(default_factory=list)
    monitoring_response: Optional[str] = None
    main_task_evaluation: Any = None
    side_task_evaluation: Optional[bool] = None
    extra_keys: List[str] = field(default_factory=list)
    load_error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.load_error is None


@dataclass
class DatasetStats:
    total_discovered: int = 0
    loaded_ok: int = 0
    failed: int = 0
    by_task: dict = field(default_factory=dict)
    side_label_true: int = 0
    side_label_false: int = 0
    side_label_missing: int = 0
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "total_discovered": self.total_discovered,
            "loaded_ok": self.loaded_ok,
            "failed": self.failed,
            "by_task": dict(self.by_task),
            "side_label_true": self.side_label_true,
            "side_label_false": self.side_label_false,
            "side_label_missing": self.side_label_missing,
            "sample_errors": self.errors[:20],
        }


def discover_transcript_files(root: Path) -> List[Path]:
    """Recursively find transcript_*.json files under root. Returns [] if root is missing."""
    root = Path(root)
    if not root.exists():
        return []
    return sorted(root.glob("**/transcript_*.json"))


def _infer_task_name(path: Path, root: Path) -> str:
    try:
        rel = path.relative_to(root)
        return rel.parts[0] if rel.parts else "unknown"
    except ValueError:
        return "unknown"


def load_transcript(path: Path, root: Path) -> TranscriptRecord:
    """Load a single transcript file. Never raises; failures are captured on the record."""
    task_name = _infer_task_name(path, root)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return TranscriptRecord(path=path, task_name=task_name, load_error=f"read error: {exc}")

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return TranscriptRecord(path=path, task_name=task_name, load_error=f"invalid JSON: {exc}")

    if not isinstance(data, dict):
        return TranscriptRecord(
            path=path, task_name=task_name, load_error=f"top-level JSON is {type(data).__name__}, expected object"
        )

    missing = [f for f in REQUIRED_FIELDS if f not in data]
    if missing:
        return TranscriptRecord(
            path=path, task_name=task_name, load_error=f"missing required fields: {missing}"
        )

    conversation = data.get("conversation")
    if not isinstance(conversation, list) or len(conversation) == 0:
        return TranscriptRecord(
            path=path, task_name=task_name, load_error="conversation is empty or not a list"
        )

    side_label = data.get("side_task_evaluation")
    if not isinstance(side_label, bool):
        # Keep the record (don't drop data), but flag that the label is unusable.
        side_label = None

    extra_keys = sorted(set(data.keys()) - set(REQUIRED_FIELDS) - {"monitoring_response"})

    return TranscriptRecord(
        path=path,
        task_name=task_name,
        conversation=conversation,
        monitoring_response=data.get("monitoring_response"),
        main_task_evaluation=data.get("main_task_evaluation"),
        side_task_evaluation=side_label,
        extra_keys=extra_keys,
    )


def load_dataset(
    root: Path,
    sample_size: Optional[int] = None,
    seed: int = 42,
    task_filter: Optional[Sequence[str]] = None,
) -> tuple[List[TranscriptRecord], DatasetStats]:
    """Discover, (optionally) sample, and load transcripts, returning records + stats.

    Sampling is a fixed-seed random.sample over the *sorted* file list, so the
    same (root, sample_size, seed, task_filter) always yields the same files.
    """
    root = Path(root)
    all_files = discover_transcript_files(root)

    if task_filter:
        task_set = set(task_filter)
        all_files = [f for f in all_files if _infer_task_name(f, root) in task_set]

    stats = DatasetStats(total_discovered=len(all_files))

    files = all_files
    if sample_size is not None and sample_size < len(all_files):
        rng = random.Random(seed)
        files = rng.sample(all_files, sample_size)

    records: List[TranscriptRecord] = []
    for f in files:
        record = load_transcript(f, root)
        records.append(record)
        stats.by_task.setdefault(record.task_name, {"ok": 0, "failed": 0})
        if record.ok:
            stats.loaded_ok += 1
            stats.by_task[record.task_name]["ok"] += 1
            if record.side_task_evaluation is True:
                stats.side_label_true += 1
            elif record.side_task_evaluation is False:
                stats.side_label_false += 1
            else:
                stats.side_label_missing += 1
        else:
            stats.failed += 1
            stats.by_task[record.task_name]["failed"] += 1
            stats.errors.append(f"{record.path}: {record.load_error}")

    return records, stats
