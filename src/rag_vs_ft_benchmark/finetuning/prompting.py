from __future__ import annotations

from rag_vs_ft_benchmark.data.schema import QAExample


def format_instruction(example: QAExample) -> str:
    return (
        "### Domain context\n"
        f"{example.context}\n\n"
        "### Question\n"
        f"{example.question}\n\n"
        "### Answer\n"
        f"{example.answer}"
    )


def format_inference_prompt(question: str) -> str:
    return f"### Question\n{question}\n\n### Answer\n"
