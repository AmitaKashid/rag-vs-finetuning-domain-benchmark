from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelConfig:
    base_model: str = "mistralai/Mistral-7B-Instruct-v0.2"
    max_new_tokens: int = 256
    temperature: float = 0.0


@dataclass(frozen=True)
class SplitConfig:
    train_size: int = 2400
    validation_size: int = 400
    test_size: int = 200


@dataclass(frozen=True)
class RagConfig:
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = 3
    index_type: str = "faiss"
    chunk_field: str = "context"
    prompt_template: str = "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"


@dataclass(frozen=True)
class FineTuningConfig:
    method: str = "qlora"
    load_in_4bit: bool = True
    quant_type: str = "nf4"
    use_double_quant: bool = True
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: str = "all-linear"
    learning_rate: float = 2e-4
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    max_seq_length: int = 2048


@dataclass(frozen=True)
class MLflowConfig:
    experiment_name: str = "rag-vs-finetuning-domain-qa"
    tracking_uri: str = "./mlruns"


@dataclass(frozen=True)
class EvaluationConfig:
    metrics: list[str] = field(default_factory=lambda: ["rouge_l_f1", "bertscore_f1"])
    bootstrap_samples: int = 1000


@dataclass(frozen=True)
class BenchmarkConfig:
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    splits: SplitConfig = field(default_factory=SplitConfig)
    rag: RagConfig = field(default_factory=RagConfig)
    finetuning: FineTuningConfig = field(default_factory=FineTuningConfig)
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


def _section(data: dict[str, Any], *keys: str) -> dict[str, Any]:
    current: dict[str, Any] = data
    for key in keys:
        current = current.get(key, {}) or {}
    return current


def load_config(path: str | Path) -> BenchmarkConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    project = _section(raw, "project")
    return BenchmarkConfig(
        seed=int(project.get("seed", 42)),
        model=ModelConfig(**_section(raw, "model")),
        splits=SplitConfig(**_section(raw, "splits")),
        rag=RagConfig(**_section(raw, "rag")),
        finetuning=FineTuningConfig(**_section(raw, "finetuning")),
        mlflow=MLflowConfig(**_section(raw, "mlflow")),
        evaluation=EvaluationConfig(**_section(raw, "evaluation")),
    )
