"""
backends/openai_backend.py
==========================
OpenAI-compatible API benchmark (works with OpenAI, Together AI, Groq, vLLM, etc.)
"""

import time
import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class OpenAIBenchResult:
    model: str
    tokens_in: int
    tokens_out: int
    ttft_ms: float
    total_ms: float
    tokens_per_sec: float
    cost_usd: float = 0.0


# Approximate pricing per million tokens (input/output)
PRICING = {
    "gpt-4o": (5.0, 15.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4-turbo": (10.0, 30.0),
    "gpt-3.5-turbo": (0.50, 1.50),
}


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    prices = PRICING.get(model, (0, 0))
    return (tokens_in * prices[0] + tokens_out * prices[1]) / 1_000_000


def bench_openai_compat(
    model: str,
    prompt: str,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    max_tokens: int = 200,
) -> Optional[OpenAIBenchResult]:
    """
    Benchmark any OpenAI-compatible API endpoint.
    Works with: OpenAI, Groq, Together AI, Fireworks, vLLM, Ollama (openai mode), etc.
    """
    try:
        from openai import OpenAI

        client = OpenAI(
            base_url=base_url or "https://api.openai.com/v1",
            api_key=api_key or os.getenv("OPENAI_API_KEY", ""),
        )

        t_start = time.perf_counter()
        t_first = None
        tokens_out = 0
        tokens_in = 0

        stream = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )

        for chunk in stream:
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta and delta.content:
                if t_first is None:
                    t_first = time.perf_counter()
                tokens_out += 1
            # Get usage from final chunk
            if hasattr(chunk, "usage") and chunk.usage:
                tokens_in = chunk.usage.prompt_tokens
                tokens_out = chunk.usage.completion_tokens

        total = time.perf_counter() - t_start
        cost = estimate_cost(model, tokens_in, tokens_out)

        return OpenAIBenchResult(
            model=model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            ttft_ms=(t_first - t_start) * 1000 if t_first else 0,
            total_ms=total * 1000,
            tokens_per_sec=tokens_out / total if total > 0 else 0,
            cost_usd=cost,
        )
    except Exception as e:
        print(f"[OpenAI/{model}] Error: {e}")
        return None


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY first")
        exit(0)

    r = bench_openai_compat("gpt-4o-mini", "Explain RAG in one sentence.")
    if r:
        print(f"Model: {r.model}")
        print(f"TTFT: {r.ttft_ms:.0f}ms")
        print(f"Speed: {r.tokens_per_sec:.1f} tok/s")
        print(f"Tokens: in={r.tokens_in} out={r.tokens_out}")
        print(f"Cost: ${r.cost_usd:.6f}")
