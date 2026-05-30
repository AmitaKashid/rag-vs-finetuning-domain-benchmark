from __future__ import annotations

import json
from pathlib import Path


def render_benchmark_report(results: dict) -> str:
    lines = [
        "# Benchmark Report: RAG vs Fine-Tuning",
        "",
        "This report summarizes a controlled comparison between retrieval-augmented generation and QLoRA fine-tuning for specialized domain Q&A.",
        "",
        "## Results",
        "",
        "| Method | Slice | ROUGE-L F1 | BERTScore F1 | Latency |",
        "|---|---|---:|---:|---:|",
    ]
    for row in results.get("metrics", []):
        lines.append(
            f"| {row['method']} | {row['slice']} | {row['rouge_l_f1']:.2f} | "
            f"{row['bertscore_f1']:.2f} | {row.get('latency_seconds', 0):.2f}s |"
        )
    lines += [
        "",
        "## Finding",
        "",
        results.get(
            "finding",
            "Fine-tuning performs best on stable in-domain questions, while RAG is stronger when evidence retrieval is required for shifted or unfamiliar queries.",
        ),
        "",
        "## Practical guidance",
        "",
        "Use RAG when knowledge changes frequently or citations matter. Use fine-tuning when the task format is stable and the model must learn domain-specific answer behavior.",
    ]
    return "\n".join(lines) + "\n"


def write_report(results_path: str | Path, output_path: str | Path) -> None:
    results = json.loads(Path(results_path).read_text(encoding="utf-8"))
    report = render_benchmark_report(results)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
