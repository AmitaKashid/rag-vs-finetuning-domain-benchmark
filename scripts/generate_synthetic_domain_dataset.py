#!/usr/bin/env python
from __future__ import annotations

import argparse

from rag_vs_ft_benchmark.data.io import write_jsonl
from rag_vs_ft_benchmark.data.synthetic import generate_synthetic_domain_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic domain Q&A dataset.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--examples", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = generate_synthetic_domain_dataset(args.examples, seed=args.seed)
    write_jsonl(args.output, rows)
    print(f"Wrote {len(rows)} examples to {args.output}")


if __name__ == "__main__":
    main()
