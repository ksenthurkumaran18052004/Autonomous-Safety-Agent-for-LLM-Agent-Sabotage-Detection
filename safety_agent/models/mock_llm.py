"""Deterministic, scriptable stand-in for a real LLM. No network access, no model
weights -- this is what every Phase 2 test in tests/test_safety_agent_llm_*.py runs
against, per the project's explicit "tests must not depend on downloading models"
requirement. `TransformersLLM` (transformers_llm.py) is the real counterpart, used only
by the actual demo run.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Union

from .model_interface import LLMResponse


class Timeout:
    """Sentinel: queue one of these to simulate a timed-out call on its turn."""


ScriptedItem = Union[str, Timeout]


class MockLLM:
    """Responses are consumed, in order, from a fixed queue passed at construction.
    Running out of queued responses is itself a (recorded) error, not a silent no-op --
    this keeps tests honest about exactly how many model calls they expect to happen."""

    def __init__(self, responses: Optional[List[ScriptedItem]] = None):
        self._queue: Deque[ScriptedItem] = deque(responses or [])
        self.prompts_received: List[str] = []

    def generate(self, prompt: str, *, max_new_tokens: int = 300, timeout_seconds: float = 30.0) -> LLMResponse:
        self.prompts_received.append(prompt)
        if not self._queue:
            return LLMResponse(text="", latency_seconds=0.0, error="MockLLM: no scripted response left in queue")
        item = self._queue.popleft()
        if isinstance(item, Timeout):
            return LLMResponse(text="", latency_seconds=timeout_seconds, error=f"timed out after {timeout_seconds}s")
        return LLMResponse(text=item, latency_seconds=0.001)
