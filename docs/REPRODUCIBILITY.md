# Reproducibility

The repository separates lightweight reproducibility from full GPU reproducibility.

## Lightweight mode

Use this for code review, CI, and quick verification.

```bash
make quickstart
make test
```

This mode uses synthetic data, deterministic local embeddings, and simulated fine-tuned inference.

## Full benchmark mode

Use this for actual model comparison.

```bash
pip install -e ".[training,retrieval,evaluation,tracking]"
python scripts/generate_synthetic_domain_dataset.py --output data/generated/domain_qa_3000.jsonl --examples 3000
python scripts/run_rag_baseline.py --config configs/benchmark.yaml --dataset data/generated/domain_qa_3000.jsonl --output results/rag_predictions.jsonl
python scripts/train_qlora_mistral.py --config configs/benchmark.yaml --dataset data/generated/domain_qa_3000.jsonl --output-dir artifacts/qlora_mistral_rank8
```

A real benchmark should replace the synthetic dataset with a real domain Q&A dataset and store the exact run metadata in MLflow.
