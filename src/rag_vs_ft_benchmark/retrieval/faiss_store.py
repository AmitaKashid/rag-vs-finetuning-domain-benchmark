from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rag_vs_ft_benchmark.data.schema import QAExample
from rag_vs_ft_benchmark.retrieval.embeddings import Embedder
from rag_vs_ft_benchmark.retrieval.vector_store import RetrievalHit


@dataclass
class FaissVectorStore:
    """FAISS-backed vector index for the full RAG benchmark.

    FAISS is imported lazily because CI and code review should not require the
    optional retrieval stack. Use this class when `faiss-cpu` and a real embedder
    are installed.
    """

    embedder: Embedder

    def __post_init__(self) -> None:
        try:
            import faiss
            import numpy as np
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("Install retrieval dependencies with `pip install -e .[retrieval]`.") from exc
        self.faiss = faiss
        self.np = np
        self.index = None
        self.examples: list[QAExample] = []

    def build(self, examples: list[QAExample]) -> None:  # pragma: no cover - optional dependency
        self.examples = list(examples)
        vectors = self.np.array(self.embedder.encode([x.context for x in examples]), dtype="float32")
        self.index = self.faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query: str, top_k: int = 3) -> list[RetrievalHit]:  # pragma: no cover
        if self.index is None:
            raise RuntimeError("FAISS index is empty. Call build() first.")
        query_vector = self.np.array(self.embedder.encode([query]), dtype="float32")
        scores, indices = self.index.search(query_vector, top_k)
        hits: list[RetrievalHit] = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
            item = self.examples[int(idx)]
            hits.append(RetrievalHit(item.id, float(score), item.context, item.answer, rank))
        return hits

    def save(self, directory: str | Path) -> None:  # pragma: no cover
        if self.index is None:
            raise RuntimeError("Nothing to save. Build the index first.")
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self.faiss.write_index(self.index, str(path / "index.faiss"))
