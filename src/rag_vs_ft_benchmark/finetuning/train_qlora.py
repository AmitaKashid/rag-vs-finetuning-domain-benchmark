from __future__ import annotations

from pathlib import Path

from rag_vs_ft_benchmark.data.io import load_jsonl
from rag_vs_ft_benchmark.finetuning.prompting import format_instruction
from rag_vs_ft_benchmark.finetuning.qlora_config import QLoRARecipe


def train_qlora_adapter(
    dataset_path: str | Path,
    output_dir: str | Path,
    recipe: QLoRARecipe,
) -> None:  # pragma: no cover - requires GPU and optional dependencies
    """Train a QLoRA adapter for specialized Q&A.

    This function is intentionally written as real training code, but kept out of
    CI because it requires a GPU, a gated model setup in many environments, and
    heavyweight optional dependencies.
    """

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            TrainingArguments,
        )
        from trl import SFTTrainer
    except ImportError as exc:
        raise RuntimeError("Install training dependencies with `pip install -e .[training]`.") from exc

    examples = load_jsonl(dataset_path)
    rows = [{"text": format_instruction(example)} for example in examples if example.split == "train"]
    dataset = Dataset.from_list(rows)

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=recipe.load_in_4bit,
        bnb_4bit_quant_type=recipe.quant_type,
        bnb_4bit_use_double_quant=recipe.use_double_quant,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(recipe.base_model, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        recipe.base_model,
        quantization_config=quantization_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(**recipe.to_lora_kwargs())
    model = get_peft_model(model, lora_config)

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=recipe.epochs,
        per_device_train_batch_size=recipe.batch_size,
        gradient_accumulation_steps=recipe.gradient_accumulation_steps,
        learning_rate=recipe.learning_rate,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="mlflow",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=args,
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=recipe.max_seq_length,
    )
    trainer.train()
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
