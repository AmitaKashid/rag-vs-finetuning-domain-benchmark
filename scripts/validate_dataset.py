#!/usr/bin/env python
from __future__ import annotations

import argparse
import json

from rag_vs_ft_benchmark.data.io import load_jsonl
from rag_vs_ft_benchmark.data.validation import validate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a benchmark dataset JSONL file.")
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    report = validate_dataset(load_jsonl(args.dataset))
    print(json.dumps(report.to_dict(), indent=2))
    if not report.is_valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
