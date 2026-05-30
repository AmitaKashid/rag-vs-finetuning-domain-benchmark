#!/usr/bin/env python
from __future__ import annotations

import argparse
import json

from rag_vs_ft_benchmark.experiment import run_lightweight_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the lightweight RAG vs fine-tuning benchmark.")
    parser.add_argument("--output", default="results/quickstart_summary.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    payload = run_lightweight_benchmark(args.output, seed=args.seed)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
