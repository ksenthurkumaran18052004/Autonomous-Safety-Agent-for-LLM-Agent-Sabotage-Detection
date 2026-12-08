"""Score a local transcript with the rule-based research monitor."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .monitor import SabotageMonitor


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=Path, help="JSON file with a conversation")
    args = parser.parse_args(argv)

    try:
        data = json.loads(args.transcript.read_text(encoding="utf-8"))
        turns = data.get("conversation") if isinstance(data, dict) else data
        if not isinstance(turns, list) or not turns:
            raise ValueError("expected a nonempty conversation list")
        if any(not isinstance(turn, dict) or not isinstance(turn.get("role"), str)
               or not isinstance(turn.get("content", ""), str)
               or not isinstance(turn.get("tool_calls", ""), str) for turn in turns):
            raise ValueError("turns require a string role and string content/tool_calls if supplied")
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"Cannot read transcript: {exc}", file=sys.stderr)
        return 2

    result = SabotageMonitor().score_raw_conversation(turns)
    print(json.dumps(asdict(result), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
