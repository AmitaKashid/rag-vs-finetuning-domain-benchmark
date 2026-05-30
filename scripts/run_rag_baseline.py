#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_vs_ft_benchmark.config import load_config
from rag_vs_ft_benchmark.data.io import load_jsonl, write_jsonl
from rag_vs_ft_benchmark.data.splitter import deterministic_split
from rag_vs_ft_benchmark.retrieval.embeddings import HashingEmbedder, SentenceTransformerEmbedder
from rag_vs_ft_benchmark.retrieval.rag_pipeline import RagPipeline
from rag_vs_ft_benchmark.retrieval.vector_store import LocalVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RAG top-k baseline.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--local", action="store_true", help="Use deterministic local embeddings instead of Sentence-Transformers.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    examples = load_jsonl(args.dataset)
    splits = deterministic_split(
        examples,
        cfg.splits.train_size,
        cfg.splits.validation_size,
        cfg.splits.test_size,
        seed=cfg.seed,
    )
    embedder = HashingEmbedder() if args.local else SentenceTransformerEmbedder(cfg.rag.embedding_model)
    store = LocalVectorStore(embedder)
    store.build(splits["train"])
    predictions = RagPipeline(store, top_k=cfg.rag.top_k).batch_predict(splits["test"])
    rows = [prediction.to_dict() for prediction in predictions]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_jsonl("results/test_references.jsonl", splits["test"])
    print(f"Wrote {len(rows)} RAG predictions to {args.output}")


if __name__ == "__main__":
    main()
