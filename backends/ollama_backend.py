"""
backends/ollama_backend.py
==========================
Ollama-specific benchmark implementation with detailed metrics.
"""

import time
import psutil
from dataclasses import dataclass
from typing import Optional


@dataclass
class OllamaBenchResult:
    model: str
    tokens_out: int
    ttft_ms: float
    total_ms: float
    tokens_per_sec: float
    eval_duration_ms: float   # from Ollama API
    prompt_eval_ms: float     # prompt processing time


def bench_ollama_detailed(model: str, prompt: str, max_tokens: int = 200) -> Optional[OllamaBenchResult]:
    """Detailed Ollama benchmark using the raw API response metadata."""
    try:
        import ollama

        t_start = time.perf_counter()
        t_first = None
        tokens = 0
        last_response = None

        stream = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )

        for chunk in stream:
            if t_first is None:
                t_first = time.perf_counter()
            tokens += 1
            last_response = chunk

        total = time.perf_counter() - t_start

        # Extract Ollama's internal timing (nanoseconds)
        eval_dur_ms = 0
        prompt_dur_ms = 0
        if last_response and hasattr(last_response, "get"):
            eval_dur_ms = last_response.get("eval_duration", 0) / 1e6
            prompt_dur_ms = last_response.get("prompt_eval_duration", 0) / 1e6

        return OllamaBenchResult(
            model=model,
            tokens_out=tokens,
            ttft_ms=(t_first - t_start) * 1000 if t_first else 0,
            total_ms=total * 1000,
            tokens_per_sec=tokens / total if total > 0 else 0,
            eval_duration_ms=eval_dur_ms,
            prompt_eval_ms=prompt_dur_ms,
        )
    except Exception as e:
        print(f"[Ollama] Error: {e}")
        return None


if __name__ == "__main__":
    r = bench_ollama_detailed("llama3.2:3b", "What is 2+2? Answer briefly.")
    if r:
        print(f"Model: {r.model}")
        print(f"Tokens: {r.tokens_out}")
        print(f"TTFT: {r.ttft_ms:.0f}ms")
        print(f"Speed: {r.tokens_per_sec:.1f} tok/s")
        print(f"Eval: {r.eval_duration_ms:.0f}ms")
        print(f"Prompt eval: {r.prompt_eval_ms:.0f}ms")
