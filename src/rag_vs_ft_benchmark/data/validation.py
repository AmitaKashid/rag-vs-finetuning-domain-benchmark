from __future__ import annotations

from dataclasses import dataclass

from rag_vs_ft_benchmark.data.schema import QAExample


@dataclass(frozen=True)
class DatasetQualityReport:
    total_examples: int
    duplicate_ids: int
    empty_questions: int
    empty_answers: int
    empty_contexts: int
    ood_examples: int

    @property
    def is_valid(self) -> bool:
        return self.duplicate_ids == 0 and self.empty_questions == 0 and self.empty_answers == 0 and self.empty_contexts == 0

    def to_dict(self) -> dict[str, int | bool]:
        return {
            "total_examples": self.total_examples,
            "duplicate_ids": self.duplicate_ids,
            "empty_questions": self.empty_questions,
            "empty_answers": self.empty_answers,
            "empty_contexts": self.empty_contexts,
            "ood_examples": self.ood_examples,
            "is_valid": self.is_valid,
        }


def validate_dataset(examples: list[QAExample]) -> DatasetQualityReport:
    ids = [example.id for example in examples]
    duplicate_ids = len(ids) - len(set(ids))
    return DatasetQualityReport(
        total_examples=len(examples),
        duplicate_ids=duplicate_ids,
        empty_questions=sum(1 for item in examples if not item.question.strip()),
        empty_answers=sum(1 for item in examples if not item.answer.strip()),
        empty_contexts=sum(1 for item in examples if not item.context.strip()),
        ood_examples=sum(1 for item in examples if item.difficulty == "ood"),
    )
