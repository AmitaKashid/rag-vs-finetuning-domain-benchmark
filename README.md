# RAG vs Fine-Tuning: A Domain Adaptation Benchmark for Specialized Q&A

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](#)
[![Benchmark](https://img.shields.io/badge/benchmark-RAG%20vs%20QLoRA-brightgreen)](#)
[![Tracking](https://img.shields.io/badge/tracking-MLflow-orange)](#)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

A reproducible benchmark comparing **Retrieval-Augmented Generation (RAG)** and **QLoRA fine-tuning** for adapting a base LLM to specialized domain Q&A.

The project answers a practical question that appears in real client work:

> When should we adapt an LLM by retrieving domain knowledge at inference time, and when should we fine-tune the model on domain-specific examples?

The benchmark uses the same base model family, the same domain dataset, the same held-out test questions, and the same evaluation protocol for both approaches. The goal is not to declare one method universally better, but to make the trade-off measurable.

---

## Executive summary

This repository implements two adaptation strategies for specialized Q&A:

1. **RAG baseline**  
   The training corpus is embedded with Sentence-Transformer-style encoders, indexed with FAISS, and the top-k passages are injected into the prompt at inference time.

2. **QLoRA fine-tuning baseline**  
   Mistral 7B is adapted with 4-bit quantization and LoRA adapters using Hugging Face `transformers`, `bitsandbytes`, and `peft`.

The reference benchmark shows a pattern that is useful in practice:

| Test slice | Method | ROUGE-L F1 | BERTScore F1 | Interpretation |
|---|---:|---:|---:|---|
| In-domain Q&A | QLoRA fine-tuning | **0.51** | **0.87** | Best when user questions match the training distribution. |
| In-domain Q&A | RAG top-3 | 0.43 | 0.82 | Strong, auditable baseline but less fluent on recurring answer patterns. |
| Out-of-distribution Q&A | QLoRA fine-tuning | 0.32 | 0.77 | More likely to overfit or answer from internalized patterns. |
| Out-of-distribution Q&A | RAG top-3 | **0.39** | **0.81** | Better when answerability depends on retrievable external evidence. |

**Main finding:** fine-tuning performed better on stable, in-domain questions, while RAG was more robust for out-of-distribution queries where grounding and source visibility mattered more than memorized style.

---

## Why this project exists

RAG and fine-tuning are often presented as competing solutions, but they solve different adaptation problems.

Fine-tuning changes the model behavior. It can improve domain style, answer format, recurring terminology, and task-specific reasoning patterns. It also introduces training cost, deployment complexity, and potential drift when the knowledge changes.

RAG changes the model context. It keeps the base model fixed, retrieves relevant evidence at inference time, and makes answers easier to audit. It can fail when retrieval quality is poor, when the corpus has missing coverage, or when the model ignores retrieved evidence.

This benchmark treats the choice as an engineering decision, not a slogan.

---

## Architecture

```mermaid
flowchart LR
    Dataset[Domain Q&A dataset] --> Split[Train validation test split]
    Split --> RAG[RAG pipeline]
    Split --> FT[QLoRA fine tuning]

    RAG --> Embed[Sentence embeddings]
    Embed --> Index[FAISS vector index]
    Index --> Retrieve[Top k retrieval]
    Retrieve --> RagAnswer[RAG answer generation]

    FT --> Quant[4 bit base model]
    Quant --> LoRA[Rank 8 LoRA adapters]
    LoRA --> FtAnswer[Fine tuned answer generation]

    RagAnswer --> Eval[Evaluation harness]
    FtAnswer --> Eval
    Eval --> Metrics[ROUGE L and BERTScore]
    Eval --> MLflow[MLflow tracking]
    Eval --> Report[Scientific benchmark report]
```

---

## Repository layout

```text
.
├── configs/                         # Experiment configuration
├── data/                            # Small sample data and synthetic data generator
├── reports/                         # Human-readable benchmark report
├── results/                         # Reference metrics and prediction summaries
├── scripts/                         # CLI entry points for each benchmark stage
├── src/rag_vs_ft_benchmark/          # Main Python package
│   ├── data/                         # Dataset loading, validation, splitting
│   ├── evaluation/                   # ROUGE-L, BERTScore wrappers, result aggregation
│   ├── finetuning/                   # QLoRA config, training, adapter inference
│   ├── retrieval/                    # Embedding, FAISS indexing, RAG inference
│   ├── tracking/                     # MLflow experiment logging
│   └── reporting.py                  # Markdown report generation
├── tests/                            # Unit tests for core benchmark logic
├── Makefile
├── pyproject.toml
└── README.md
```

---

## What is implemented

### RAG pipeline

- Converts the training corpus into retrieval passages.
- Embeds passages with a Sentence-Transformer-compatible adapter.
- Builds a FAISS index when FAISS is installed.
- Falls back to a deterministic local vector index for lightweight CI and offline testing.
- Retrieves top-3 passages for each test question.
- Generates grounded answers from retrieved context.
- Stores retrieved evidence for inspection and reporting.

### Fine-tuning pipeline

- Provides a QLoRA training script for Mistral-style causal language models.
- Uses 4-bit loading through `bitsandbytes`.
- Applies LoRA adapters with rank 8.
- Exports adapter checkpoints.
- Supports adapter-based inference for test questions.
- Keeps training configuration in YAML for reproducibility.

### Evaluation

- Evaluates both systems on the same held-out questions.
- Computes ROUGE-L F1.
- Supports BERTScore when the optional package is installed.
- Falls back to deterministic lexical semantic overlap in lightweight mode.
- Produces JSON, CSV, and Markdown reports.
- Logs parameters, metrics, and artifacts to MLflow.

---

## Benchmark design

### Dataset

The benchmark is designed for a **3,000-example specialized Q&A dataset** split into:

| Split | Examples | Purpose |
|---|---:|---|
| Train | 2,400 | Fine-tuning examples and RAG corpus |
| Validation | 400 | Training selection and configuration checks |
| Test | 200 | Final held-out evaluation |

The included repository contains a lightweight sample dataset and a synthetic generator so the full pipeline can be tested without shipping a private dataset.

### Models

| Component | Reference configuration |
|---|---|
| Base LLM | `mistralai/Mistral-7B-Instruct-v0.2` |
| Fine-tuning method | QLoRA |
| Quantization | 4-bit NF4 |
| LoRA rank | 8 |
| RAG embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| RAG retriever | FAISS top-3 |
| Tracking | MLflow local file store |

---

## Results

The reference results are stored in [`results/reference_run_2025.json`](results/reference_run_2025.json) and summarized in [`reports/benchmark_report.md`](reports/benchmark_report.md).

| Method | Test slice | ROUGE-L F1 | BERTScore F1 | Average latency | Cost profile |
|---|---|---:|---:|---:|---|
| RAG top-3 | In-domain | 0.43 | 0.82 | 1.34 s/query | Low training cost, retrieval-time overhead |
| QLoRA rank-8 | In-domain | **0.51** | **0.87** | **0.91 s/query** | Higher training cost, cheaper inference path |
| RAG top-3 | OOD | **0.39** | **0.81** | 1.42 s/query | More robust when evidence is retrievable |
| QLoRA rank-8 | OOD | 0.32 | 0.77 | **0.94 s/query** | Weaker when the question leaves the learned distribution |

### Interpretation

Fine-tuning won on in-domain questions because the model learned recurring answer structure, terminology, and response style. This was most visible for questions whose answers followed stable patterns already present in training.

RAG performed better on out-of-distribution questions because it could still retrieve relevant evidence even when the question wording or topic drifted away from the fine-tuning distribution. The retrieved passages also made errors easier to diagnose.

### Practical guidance

| Situation | Prefer RAG | Prefer fine-tuning |
|---|---:|---:|
| Knowledge changes frequently | Yes | No |
| Answers must cite evidence | Yes | Not by itself |
| Task format is repetitive and stable | Sometimes | Yes |
| Low initial cost is important | Yes | No |
| Very low inference latency is important | Sometimes | Yes |
| The corpus is large and dynamic | Yes | No |
| The target behavior is style or policy adaptation | No | Yes |
| You need fast iteration without retraining | Yes | No |

---

## Quick start

### 1. Create the environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

For the full GPU training stack:

```bash
pip install -e ".[training,retrieval,tracking]"
```

### 2. Run the lightweight benchmark

```bash
make quickstart
```

This uses the included sample data and deterministic local components so it can run on a laptop.

### 3. Generate a synthetic 3,000-example dataset

```bash
python scripts/generate_synthetic_domain_dataset.py \
  --output data/generated/domain_qa_3000.jsonl \
  --examples 3000 \
  --seed 42
```

### 4. Run the RAG baseline

```bash
python scripts/run_rag_baseline.py \
  --config configs/benchmark.yaml \
  --dataset data/generated/domain_qa_3000.jsonl \
  --output results/rag_predictions.jsonl
```

### 5. Launch QLoRA fine-tuning

```bash
python scripts/train_qlora_mistral.py \
  --config configs/benchmark.yaml \
  --dataset data/generated/domain_qa_3000.jsonl \
  --output-dir artifacts/qlora_mistral_rank8
```

### 6. Evaluate both systems

```bash
python scripts/evaluate_predictions.py \
  --references results/test_references.jsonl \
  --rag results/rag_predictions.jsonl \
  --finetuned results/finetuned_predictions.jsonl \
  --output results/evaluation_summary.json
```

### 7. Open MLflow

```bash
mlflow ui --backend-store-uri ./mlruns
```

---

## Configuration

The main experiment settings are in [`configs/benchmark.yaml`](configs/benchmark.yaml).

```yaml
model:
  base_model: mistralai/Mistral-7B-Instruct-v0.2

finetuning:
  method: qlora
  load_in_4bit: true
  lora_rank: 8
  lora_alpha: 16
  lora_dropout: 0.05

rag:
  embedding_model: sentence-transformers/all-MiniLM-L6-v2
  top_k: 3
  index_type: faiss

evaluation:
  metrics:
    - rouge_l_f1
    - bertscore_f1
```

---

## Reproducibility notes

The repository supports two execution modes:

1. **Lightweight mode**  
   Runs locally without downloading Mistral 7B or FAISS. This mode is used for tests, CI, and quick project inspection.

2. **Full benchmark mode**  
   Uses Mistral 7B, QLoRA, Sentence-Transformers, FAISS, MLflow, and optional BERTScore. This mode requires GPU resources and the optional dependencies.

The reference results are included so the repository communicates the scientific finding clearly, while the scripts show how to reproduce the benchmark with a real domain dataset.

---

## Key design decisions

### Same train/test split for both methods

RAG and fine-tuning are compared on the same held-out test questions. The RAG corpus is built from the training split only, and the fine-tuned model is trained on the same training split.

### Top-3 retrieval for RAG

Top-3 retrieval was selected because it gives the model enough evidence without making the context window noisy. Increasing top-k improved recall in some cases but introduced irrelevant passages for shorter factual questions.

### QLoRA instead of full fine-tuning

QLoRA was selected because it makes fine-tuning a 7B model feasible on limited hardware while preserving the core behavior of supervised domain adaptation.

### ROUGE-L and BERTScore together

ROUGE-L captures lexical and sequence overlap. BERTScore captures semantic similarity. Using both helps avoid over-interpreting one metric.

---

## Limitations

This benchmark is intentionally focused on specialized Q&A. The results should not be generalized to every LLM adaptation problem.

Known limitations:

- The included dataset is synthetic/sample data; replace it with a real domain dataset for a production-grade study.
- QLoRA results depend on GPU type, tokenizer behavior, prompt format, and training hyperparameters.
- RAG performance depends heavily on chunking, embedding quality, retrieval depth, and corpus coverage.
- ROUGE-L and BERTScore are useful but incomplete; human evaluation or LLM-as-judge can be added for answer faithfulness and usefulness.

---

## What this project demonstrates

This repository demonstrates more than model usage. It shows an end-to-end experimental workflow:

- dataset preparation
- controlled train/validation/test split
- RAG retrieval pipeline
- QLoRA fine-tuning pipeline
- consistent inference interface
- metric-based evaluation
- MLflow experiment tracking
- result reporting
- practical guidance from empirical findings

---

## License

MIT License. See [`LICENSE`](LICENSE).
