from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from rag_vs_ft_benchmark.data.schema import QAExample
from rag_vs_ft_benchmark.retrieval.embeddings import Embedder, Vector


@dataclass(frozen=True)
class RetrievalHit:
    example_id: str
    score: float
    text: str
    answer: str
    rank: int


class LocalVectorStore:
    """Small in-process vector index used for CI and laptop demos.

    The full experiment can use FAISS through `FaissVectorStore`, but this class
    keeps the benchmark runnable in minimal environments.
    """

    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.examples: list[QAExample] = []
        self.vectors: list[Vector] = []

    def build(self, examples: list[QAExample]) -> None:
        self.examples = list(examples)
        self.vectors = self.embedder.encode([item.context for item in examples])

    def search(self, query: str, top_k: int = 3) -> list[RetrievalHit]:
        if not self.examples:
            raise RuntimeError("Vector store is empty. Call build() first.")
        query_vec = self.embedder.encode([query])[0]
        scored = [
            (idx, cosine_similarity(query_vec, vector))
            for idx, vector in enumerate(self.vectors)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        hits: list[RetrievalHit] = []
        for rank, (idx, score) in enumerate(scored[:top_k], start=1):
            item = self.examples[idx]
            hits.append(
                RetrievalHit(
                    example_id=item.id,
                    score=score,
                    text=item.context,
                    answer=item.answer,
                    rank=rank,
                )
            )
        return hits

    def save(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        payload = {
            "examples": [x.to_dict() for x in self.examples],
            "vectors": self.vectors,
        }
        (path / "local_vector_store.json").write_text(json.dumps(payload), encoding="utf-8")


def cosine_similarity(a: Vector, b: Vector) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (norm_a * norm_b)
