#!/usr/bin/env python
from __future__ import annotations

import argparse

from rag_vs_ft_benchmark.config import load_config
from rag_vs_ft_benchmark.finetuning.qlora_config import QLoRARecipe
from rag_vs_ft_benchmark.finetuning.train_qlora import train_qlora_adapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Mistral QLoRA adapter for domain Q&A.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ft = cfg.finetuning
    recipe = QLoRARecipe(
        base_model=cfg.model.base_model,
        rank=ft.lora_rank,
        alpha=ft.lora_alpha,
        dropout=ft.lora_dropout,
        target_modules=ft.target_modules,
        load_in_4bit=ft.load_in_4bit,
        quant_type=ft.quant_type,
        use_double_quant=ft.use_double_quant,
        learning_rate=ft.learning_rate,
        epochs=ft.num_train_epochs,
        batch_size=ft.per_device_train_batch_size,
        gradient_accumulation_steps=ft.gradient_accumulation_steps,
        max_seq_length=ft.max_seq_length,
    )
    train_qlora_adapter(args.dataset, args.output_dir, recipe)


if __name__ == "__main__":
    main()
