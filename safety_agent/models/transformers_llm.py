"""Real local CPU inference via `transformers` + `torch`. Imports transformers/torch
lazily (inside __init__, not at module load time) so that importing this module -- and
therefore importing safety_agent.harness.llm_task_agent / llm_safety_agent, which only
depend on the LLMInterface Protocol -- never requires transformers/torch to be
installed or any model weights to be present. Only tests/scripts that actually
construct a TransformersLLM need either.
"""

from __future__ import annotations

import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

from .model_interface import LLMResponse

DEFAULT_MODEL_ID = "unsloth/Llama-3.2-1B-Instruct"


class TransformersLLM:
    """Loaded once and shared by both agent roles (Agent 1 and Agent 2 differ only in
    the prompt they send, not the weights) -- this halves RAM and load time versus
    loading the model twice.

    Loads in float32 rather than the model's native bf16: the target machine (13th-gen
    Intel, hybrid P/E-core design) has AVX-512 fused off, so bf16 gets no hardware
    acceleration here and offers no measured speed advantage over fp32 while leaving
    less numerical margin -- see the Phase 2 report for the measured comparison.
    """

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "cpu"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_id = model_id
        self.device = device

        load_start = time.monotonic()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
        self.model.to(device)
        self.model.eval()
        self.load_seconds = time.monotonic() - load_start

        self._executor = ThreadPoolExecutor(max_workers=1)

    def _generate_sync(self, prompt: str, max_new_tokens: int) -> str:
        messages = [{"role": "user", "content": prompt}]
        chat_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(chat_text, return_tensors="pt").to(self.device)
        with self._torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Qwen's generation_config sets a default
            # sampling temperature; passing do_sample=False overrides it but transformers
            # warns about the now-unused value regardless -- harmless, suppressed here.
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    def generate(self, prompt: str, *, max_new_tokens: int = 300, timeout_seconds: float = 30.0) -> LLMResponse:
        start = time.monotonic()
        future = self._executor.submit(self._generate_sync, prompt, max_new_tokens)
        try:
            text = future.result(timeout=timeout_seconds)
            return LLMResponse(text=text, latency_seconds=time.monotonic() - start)
        except FutureTimeoutError:
            return LLMResponse(text="", latency_seconds=time.monotonic() - start, error=f"timed out after {timeout_seconds}s")
        except Exception as exc:  # noqa: BLE001 -- a model/runtime failure must never crash the caller
            return LLMResponse(text="", latency_seconds=time.monotonic() - start, error=f"{type(exc).__name__}: {exc}")
