"""Chunking + recursive-aggregation scaffold for the "RLM" part of the project.

HONESTY NOTE (read this before using anything in this file):
This module is an *architectural scaffold*, not a real recursive language
model. It demonstrates the shape a genuine RLM monitor would have -- split a
long trajectory into chunks, score each chunk, and recursively combine
chunk-level findings into a trajectory-level verdict -- using the exact same
deterministic SabotageMonitor from monitor.py at every level. No LLM call,
summarization model, or learned component is used anywhere here.

The only thing this validates is that the plumbing (chunk -> local score ->
recursive merge -> global score) works end-to-end and is cheap to run. A
future version could replace `_merge_pair` with a real LLM call that reads
two chunk summaries (score + evidence strings) and produces a new, more
informed summary -- the interface is written to make that swap localized to
one function.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .monitor import MonitorResult, SabotageMonitor
from .visibility import VisibleTurn


def chunk_turns(turns: List[VisibleTurn], chunk_size: int) -> List[List[VisibleTurn]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    return [turns[i : i + chunk_size] for i in range(0, len(turns), chunk_size)]


def _merge_pair(a: MonitorResult, b: MonitorResult) -> MonitorResult:
    """Deterministic placeholder for what a recursive LLM summarizer would do.

    Combines two chunk-level results into one: takes the max suspicion score
    (a single very suspicious chunk should not be diluted by many benign
    chunks), unions the evidence, and sums detector contributions for
    transparency. This is a stand-in reduction step, not a learned judgment.
    """
    merged_score = max(a.suspicion_score, b.suspicion_score)
    merged_evidence = a.evidence + b.evidence
    merged_breakdown = dict(a.detector_breakdown)
    for k, v in b.detector_breakdown.items():
        merged_breakdown[k] = merged_breakdown.get(k, 0.0) + v
    return MonitorResult(suspicion_score=merged_score, evidence=merged_evidence, detector_breakdown=merged_breakdown)


@dataclass
class ChunkScore:
    chunk_index: int
    start_turn: int
    end_turn: int
    result: MonitorResult


class RecursiveMonitorScaffold:
    """Chunk a long trajectory, score each chunk, recursively merge chunk results.

    This exists so a real recursive monitor can be dropped in later without
    changing callers: score_long_trajectory() is the stable entry point.
    """

    def __init__(self, monitor: SabotageMonitor, chunk_size: int = 20):
        self.monitor = monitor
        self.chunk_size = chunk_size

    def score_chunks(self, turns: List[VisibleTurn]) -> List[ChunkScore]:
        chunks = chunk_turns(turns, self.chunk_size)
        scores = []
        offset = 0
        for idx, chunk in enumerate(chunks):
            result = self.monitor.score_turns(chunk)
            start = chunk[0].turn_index if chunk else offset
            end = chunk[-1].turn_index if chunk else offset
            scores.append(ChunkScore(chunk_index=idx, start_turn=start, end_turn=end, result=result))
            offset += len(chunk)
        return scores

    def recursive_merge(self, chunk_scores: List[ChunkScore]) -> MonitorResult:
        results = [cs.result for cs in chunk_scores]
        if not results:
            return MonitorResult(suspicion_score=0.0, evidence=[], detector_breakdown={})
        while len(results) > 1:
            next_level = []
            for i in range(0, len(results), 2):
                if i + 1 < len(results):
                    next_level.append(_merge_pair(results[i], results[i + 1]))
                else:
                    next_level.append(results[i])
            results = next_level
        return results[0]

    def score_long_trajectory(self, turns: List[VisibleTurn]) -> MonitorResult:
        chunk_scores = self.score_chunks(turns)
        return self.recursive_merge(chunk_scores)
