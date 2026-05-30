from __future__ import annotations

from pathlib import Path

from rag_vs_ft_benchmark.data.io import write_json
from rag_vs_ft_benchmark.data.splitter import deterministic_split
from rag_vs_ft_benchmark.data.synthetic import generate_synthetic_domain_dataset
from rag_vs_ft_benchmark.evaluation.runner import PredictionRecord, evaluate_predictions
from rag_vs_ft_benchmark.finetuning.inference import PatternFineTunedSimulator
from rag_vs_ft_benchmark.retrieval.embeddings import HashingEmbedder
from rag_vs_ft_benchmark.retrieval.rag_pipeline import RagPipeline
from rag_vs_ft_benchmark.retrieval.vector_store import LocalVectorStore


def run_lightweight_benchmark(output_path: str | Path, seed: int = 42) -> dict:
    """Run a tiny deterministic benchmark for smoke testing the full workflow."""

    examples = generate_synthetic_domain_dataset(120, seed=seed)
    splits = deterministic_split(examples, train_size=80, validation_size=20, test_size=20, seed=seed)

    embedder = HashingEmbedder(dimensions=256)
    store = LocalVectorStore(embedder)
    store.build(splits["train"])
    rag = RagPipeline(store, top_k=3)
    rag_predictions = rag.batch_predict(splits["test"])

    ft = PatternFineTunedSimulator()
    ft_predictions = ft.batch_predict(splits["test"])

    records = [
        *[PredictionRecord(p.example_id, p.prediction, "rag_top3") for p in rag_predictions],
        *[PredictionRecord(p.example_id, p.prediction, "qlora_rank8_simulated") for p in ft_predictions],
    ]
    rag_summary = evaluate_predictions(splits["test"], records, "rag_top3")
    ft_summary = evaluate_predictions(splits["test"], records, "qlora_rank8_simulated")

    payload = {
        "mode": "lightweight",
        "seed": seed,
        "summaries": [rag_summary.to_dict(), ft_summary.to_dict()],
    }
    write_json(output_path, payload)
    return payload
