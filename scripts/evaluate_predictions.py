#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_vs_ft_benchmark.data.io import load_jsonl, write_json
from rag_vs_ft_benchmark.evaluation.runner import PredictionRecord, evaluate_predictions


def load_predictions(path: str, method: str) -> list[PredictionRecord]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(PredictionRecord(id=row["id"], prediction=row["prediction"], method=method))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG and fine-tuned predictions.")
    parser.add_argument("--references", required=True)
    parser.add_argument("--rag", required=True)
    parser.add_argument("--finetuned", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    references = load_jsonl(args.references)
    predictions = load_predictions(args.rag, "rag_top3") + load_predictions(args.finetuned, "qlora_rank8")
    payload = {
        "summaries": [
            evaluate_predictions(references, predictions, "rag_top3").to_dict(),
            evaluate_predictions(references, predictions, "qlora_rank8").to_dict(),
        ]
    }
    write_json(args.output, payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
