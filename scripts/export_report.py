#!/usr/bin/env python
from __future__ import annotations

import argparse

from rag_vs_ft_benchmark.reporting import write_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a Markdown benchmark report.")
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    write_report(args.results, args.output)
    print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
