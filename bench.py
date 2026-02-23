"""
bench.py
========
Main benchmark runner — measures tokens/sec, latency, VRAM for each backend.
Usage: python bench.py --backends ollama openai --models llama3.2:3b gpt-4o-mini
"""

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

import psutil
from rich.console import Console
from rich.table import Table

console = Console()


@dataclass
class BenchResult:
    backend: str
    model: str
    prompt_tokens: int
    output_tokens: int
    ttft_ms: float          # time to first token
    total_ms: float         # total generation time
    tokens_per_sec: float
    ram_delta_mb: float
    vram_mb: float = 0.0

    @property
    def summary(self) -> str:
        return (
            f"{self.backend:12} | {self.model:22} | "
            f"TTFT: {self.ttft_ms:6.0f}ms | "
            f"{self.tokens_per_sec:7.1f} tok/s | "
            f"RAM Δ{self.ram_delta_mb:+.0f}MB"
        )


def get_ram_mb() -> float:
    return psutil.Process().memory_info().rss / 1024 / 1024


def get_vram_mb() -> float:
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return float(result.stdout.strip().split("\n")[0])
    except Exception:
        pass
    return 0.0


# ──────────────────────────────────────────────
# Backend implementations
# ──────────────────────────────────────────────

def bench_ollama(model: str, prompt: str, max_tokens: int = 200) -> Optional[BenchResult]:
    try:
        import ollama
        ram_before = get_ram_mb()
        vram_before = get_vram_mb()
        t_start = time.perf_counter()
        t_first = None
        tokens = 0

        stream = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}], stream=True)
        for chunk in stream:
            if t_first is None:
                t_first = time.perf_counter()
            tokens += 1

        total = time.perf_counter() - t_start
        ram_after = get_ram_mb()
        vram_after = get_vram_mb()

        return BenchResult(
            backend="ollama",
            model=model,
            prompt_tokens=len(prompt.split()),
            output_tokens=tokens,
            ttft_ms=(t_first - t_start) * 1000 if t_first else 0,
            total_ms=total * 1000,
            tokens_per_sec=tokens / total if total > 0 else 0,
            ram_delta_mb=ram_after - ram_before,
            vram_mb=max(0, vram_after - vram_before),
        )
    except Exception as e:
        console.print(f"[red][Ollama/{model}] Error: {e}[/red]")
        return None


def bench_openai(model: str, prompt: str, max_tokens: int = 200) -> Optional[BenchResult]:
    try:
        from openai import OpenAI
        client = OpenAI()
        ram_before = get_ram_mb()
        t_start = time.perf_counter()
        t_first = None
        tokens = 0

        stream = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices[0].delta.content:
                if t_first is None:
                    t_first = time.perf_counter()
                tokens += 1

        total = time.perf_counter() - t_start
        ram_after = get_ram_mb()

        return BenchResult(
            backend="openai",
            model=model,
            prompt_tokens=len(prompt.split()),
            output_tokens=tokens,
            ttft_ms=(t_first - t_start) * 1000 if t_first else 0,
            total_ms=total * 1000,
            tokens_per_sec=tokens / total if total > 0 else 0,
            ram_delta_mb=ram_after - ram_before,
        )
    except Exception as e:
        console.print(f"[red][OpenAI/{model}] Error: {e}[/red]")
        return None


# ──────────────────────────────────────────────
# Display
# ──────────────────────────────────────────────

def print_results(results: List[BenchResult]) -> None:
    table = Table(title="🏆 LLM Inference Benchmark Results", show_lines=True)
    table.add_column("Backend", style="cyan")
    table.add_column("Model", style="yellow")
    table.add_column("TTFT", justify="right")
    table.add_column("Total", justify="right")
    table.add_column("tok/s", justify="right", style="green")
    table.add_column("Tokens Out", justify="right")
    table.add_column("RAM Δ", justify="right")

    for r in sorted(results, key=lambda x: x.tokens_per_sec, reverse=True):
        table.add_row(
            r.backend, r.model,
            f"{r.ttft_ms:.0f}ms",
            f"{r.total_ms/1000:.1f}s",
            f"{r.tokens_per_sec:.1f}",
            str(r.output_tokens),
            f"{r.ram_delta_mb:+.0f}MB",
        )
    console.print(table)


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

DEFAULT_PROMPT = (
    "Explain what Retrieval-Augmented Generation (RAG) is, covering: "
    "document loading, text chunking, embedding generation, vector storage, "
    "similarity retrieval, and LLM generation. Be detailed."
)


def main():
    parser = argparse.ArgumentParser(description="LLM Inference Benchmark")
    parser.add_argument("--backends", nargs="+", default=["ollama"], choices=["ollama", "openai"])
    parser.add_argument("--models", nargs="+", default=["llama3.2:3b"])
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--runs", type=int, default=1, help="Runs per backend/model pair")
    parser.add_argument("--output", default="results/bench_results.json")
    args = parser.parse_args()

    console.print(f"\n[bold]LLM Inference Benchmark[/bold]")
    console.print(f"Backends: {args.backends}")
    console.print(f"Models: {args.models}")
    console.print(f"Prompt: {args.prompt[:80]}...\n")

    results = []

    backend_fns = {"ollama": bench_ollama, "openai": bench_openai}

    for backend in args.backends:
        for model in args.models:
            for run in range(args.runs):
                console.print(f"  [{backend}] {model} (run {run+1}/{args.runs})...")
                fn = backend_fns.get(backend)
                if fn:
                    r = fn(model, args.prompt, args.max_tokens)
                    if r:
                        results.append(r)
                        console.print(f"    ✅ {r.tokens_per_sec:.1f} tok/s | TTFT {r.ttft_ms:.0f}ms")

    if results:
        print_results(results)
        Path(args.output).parent.mkdir(exist_ok=True)
        with open(args.output, "w") as f:
            json.dump([asdict(r) for r in results], f, indent=2)
        console.print(f"\nResults saved to [green]{args.output}[/green]")
    else:
        console.print("[red]No results collected.[/red]")


if __name__ == "__main__":
    main()
