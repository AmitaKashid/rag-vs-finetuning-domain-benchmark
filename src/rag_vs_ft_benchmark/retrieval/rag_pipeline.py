from __future__ import annotations

from dataclasses import dataclass

from rag_vs_ft_benchmark.data.schema import QAExample
from rag_vs_ft_benchmark.retrieval.vector_store import LocalVectorStore, RetrievalHit


@dataclass(frozen=True)
class RagPrediction:
    example_id: str
    question: str
    prediction: str
    retrieved: list[RetrievalHit]

    def to_dict(self) -> dict:
        return {
            "id": self.example_id,
            "question": self.question,
            "prediction": self.prediction,
            "retrieved": [hit.__dict__ for hit in self.retrieved],
        }


class ExtractiveRagGenerator:
    """Grounded answer generator used for deterministic benchmarking.

    Full LLM generation can be plugged in here, but this extractor keeps the
    benchmark reproducible and ensures every generated answer is traceable to
    retrieved evidence.
    """

    def generate(self, question: str, hits: list[RetrievalHit]) -> str:
        if not hits:
            return "I do not have enough retrieved domain context to answer the question."
        best = hits[0]
        return (
            f"Based on retrieved policy evidence, {best.answer} "
            f"[source: {best.example_id}, score={best.score:.3f}]"
        )


class RagPipeline:
    def __init__(self, vector_store: LocalVectorStore, top_k: int = 3):
        self.vector_store = vector_store
        self.top_k = top_k
        self.generator = ExtractiveRagGenerator()

    def predict(self, example: QAExample) -> RagPrediction:
        hits = self.vector_store.search(example.question, top_k=self.top_k)
        prediction = self.generator.generate(example.question, hits)
        return RagPrediction(example.id, example.question, prediction, hits)

    def batch_predict(self, examples: list[QAExample]) -> list[RagPrediction]:
        return [self.predict(example) for example in examples]
