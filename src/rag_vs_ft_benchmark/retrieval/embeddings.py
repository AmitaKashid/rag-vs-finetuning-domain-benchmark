from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Protocol

Vector = list[float]


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> list[Vector]: ...


@dataclass
class HashingEmbedder:
    """Deterministic lightweight embedder used for tests and offline demos.

    This is not a replacement for Sentence-Transformers in the full benchmark.
    It exists so the repository can be tested without network access or a GPU.
    """

    dimensions: int = 256

    def encode(self, texts: list[str]) -> list[Vector]:
        return [self._encode_one(text) for text in texts]

    def _encode_one(self, text: str) -> Vector:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
        for token in tokens:
            digest = hashlib.sha1(token.encode("utf-8")).hexdigest()
            idx = int(digest[:8], 16) % self.dimensions
            sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
            vector[idx] += sign
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]


class SentenceTransformerEmbedder:
    """Sentence-Transformers adapter loaded lazily to keep core tests lightweight."""

    def __init__(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "sentence-transformers is not installed. Install with `pip install -e .[retrieval]`."
            ) from exc
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> list[Vector]:  # pragma: no cover - requires optional dependency
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()
