"""
visualize.py
============
Plot benchmark results as bar charts.
Usage: python visualize.py --input results/sample_results.json
"""

import json
import argparse
from pathlib import Path


def plot_results(results_path: str, output_dir: str = "results") -> None:
    """Generate bar charts for tokens/sec, TTFT, and RAM usage."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("matplotlib not installed. Run: pip install matplotlib")
        return

    with open(results_path) as f:
        results = json.load(f)

    if not results:
        print("No results to visualize")
        return

    # Prepare data
    labels = [f"{r['backend']}\n{r['model']}" for r in results]
    tps = [r["tokens_per_sec"] for r in results]
    ttft = [r["ttft_ms"] for r in results]
    ram = [r["ram_delta_mb"] for r in results]

    colors = plt.cm.Set2.colors
    bar_colors = [colors[i % len(colors)] for i in range(len(results))]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("LLM Inference Benchmark", fontsize=14, fontweight="bold")

    # Plot 1: Tokens per second
    axes[0].bar(labels, tps, color=bar_colors)
    axes[0].set_title("Throughput (tokens/sec)")
    axes[0].set_ylabel("tokens/sec")
    axes[0].set_xlabel("Backend / Model")
    for i, v in enumerate(tps):
        axes[0].text(i, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=9)

    # Plot 2: Time to First Token
    axes[1].bar(labels, ttft, color=bar_colors)
    axes[1].set_title("Time to First Token (ms)")
    axes[1].set_ylabel("milliseconds")
    axes[1].set_xlabel("Backend / Model")
    for i, v in enumerate(ttft):
        axes[1].text(i, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=9)

    # Plot 3: RAM usage
    if any(abs(r) > 0 for r in ram):
        axes[2].bar(labels, ram, color=bar_colors)
        axes[2].set_title("RAM Usage Δ (MB)")
        axes[2].set_ylabel("MB")
        axes[2].set_xlabel("Backend / Model")
    else:
        axes[2].text(0.5, 0.5, "No RAM data", ha="center", va="center", transform=axes[2].transAxes)
        axes[2].set_title("RAM Usage Δ (MB)")

    plt.tight_layout()
    output_path = Path(output_dir) / "benchmark_results.png"
    Path(output_dir).mkdir(exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"✅ Chart saved to {output_path}")
    plt.show()


def print_summary_table(results_path: str) -> None:
    """Print a rich table summary."""
    try:
        from rich.table import Table
        from rich.console import Console
        console = Console()
    except ImportError:
        print("rich not installed. Run: pip install rich")
        return

    with open(results_path) as f:
        results = json.load(f)

    table = Table(title="Benchmark Results", show_lines=True)
    for col in ["Backend", "Model", "TTFT (ms)", "tok/s", "Total (s)", "Output tokens"]:
        table.add_column(col, justify="right" if col not in ["Backend", "Model"] else "left")

    for r in sorted(results, key=lambda x: x["tokens_per_sec"], reverse=True):
        table.add_row(
            r["backend"], r["model"],
            f"{r['ttft_ms']:.0f}",
            f"{r['tokens_per_sec']:.1f}",
            f"{r['total_ms']/1000:.2f}",
            str(r["output_tokens"]),
        )
    console.print(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/sample_results.json")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    print_summary_table(args.input)
    if not args.no_plot:
        plot_results(args.input)
