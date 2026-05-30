from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SplitName = Literal["train", "validation", "test"]
Difficulty = Literal["in_domain", "ood"]


@dataclass(frozen=True)
class QAExample:
    """Single domain Q&A item used by both RAG and fine-tuning pipelines."""

    id: str
    question: str
    answer: str
    context: str
    domain: str = "synthetic_domain"
    split: SplitName | None = None
    difficulty: Difficulty = "in_domain"
    source: str = "generated"

    def to_dict(self) -> dict[str, str | None]:
        return {
            "id": self.id,
            "question": self.question,
            "answer": self.answer,
            "context": self.context,
            "domain": self.domain,
            "split": self.split,
            "difficulty": self.difficulty,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, row: dict) -> "QAExample":
        required = ["id", "question", "answer", "context"]
        missing = [field for field in required if not row.get(field)]
        if missing:
            raise ValueError(f"Missing required fields: {', '.join(missing)}")
        return cls(
            id=str(row["id"]),
            question=str(row["question"]),
            answer=str(row["answer"]),
            context=str(row["context"]),
            domain=str(row.get("domain", "synthetic_domain")),
            split=row.get("split"),
            difficulty=row.get("difficulty", "in_domain"),
            source=str(row.get("source", "generated")),
        )
