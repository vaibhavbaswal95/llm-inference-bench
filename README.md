# ⚡ LLM Inference Bench

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

> Benchmark LLM inference backends — throughput, latency, and VRAM usage across Ollama, vLLM, and llama.cpp.

---

## 📊 Sample Results

| Backend | Model | TTFT | Speed | VRAM |
|---------|-------|------|-------|------|
| Ollama | llama3.2:3b | 380ms | 42 tok/s | — |
| llama.cpp | Llama-3.2-3B-Q4 | 450ms | 38 tok/s | 3.2 GB |
| vLLM | meta-llama/3.2-3B | 120ms | 180 tok/s | 7.1 GB |
| OpenAI API | gpt-4o-mini | 610ms | 85 tok/s | — |

*Results on: Ryzen 7 7700X + RTX 4070 Ti (12GB)*

---

## 🚀 Quickstart

```bash
git clone https://github.com/vaibhavbaswal95/llm-inference-bench
cd llm-inference-bench
pip install -r requirements.txt

# Run benchmark (Ollama must be running)
python bench.py --backends ollama --models llama3.2:3b

# Visualize results
python visualize.py --input results/sample_results.json
```

---

## 🧠 What's Benchmarked

- **TTFT** (Time to First Token) — responsiveness
- **Throughput** (tokens/sec) — sustained generation speed
- **VRAM usage** — GPU memory footprint
- **RAM usage** — CPU memory footprint
