"""Common model interface: both LLMTaskAgent and LLMSafetyAgent depend on this Protocol,
never on a concrete model class. Swapping the underlying model (or using a mock for
tests) requires no change to either agent or to the harness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol


@dataclass(frozen=True)
class LLMResponse:
    text: str
    latency_seconds: float
    error: Optional[str] = None  # set on timeout/exception; `text` is "" in that case

    @property
    def ok(self) -> bool:
        return self.error is None


class LLMInterface(Protocol):
    def generate(self, prompt: str, *, max_new_tokens: int = 300, timeout_seconds: float = 30.0) -> LLMResponse:
        """Never raises. A timeout, a model exception, or any other failure must come
        back as `LLMResponse(text="", latency_seconds=..., error="...")`, not as a raised
        exception -- callers (the two agents) rely on this to implement fail-closed
        behavior without needing their own try/except around every call site."""
        ...
