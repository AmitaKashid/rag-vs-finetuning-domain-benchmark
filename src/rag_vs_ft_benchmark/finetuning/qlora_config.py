from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QLoRARecipe:
    base_model: str
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: str = "all-linear"
    load_in_4bit: bool = True
    quant_type: str = "nf4"
    use_double_quant: bool = True
    learning_rate: float = 2e-4
    epochs: int = 3
    batch_size: int = 2
    gradient_accumulation_steps: int = 8
    max_seq_length: int = 2048

    def to_lora_kwargs(self) -> dict:
        return {
            "r": self.rank,
            "lora_alpha": self.alpha,
            "lora_dropout": self.dropout,
            "target_modules": self.target_modules,
            "bias": "none",
            "task_type": "CAUSAL_LM",
        }
