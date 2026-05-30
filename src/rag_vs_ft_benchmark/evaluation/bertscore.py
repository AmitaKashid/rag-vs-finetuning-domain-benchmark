from __future__ import annotations

from rag_vs_ft_benchmark.evaluation.rouge import tokenize


def lexical_semantic_f1(prediction: str, reference: str) -> float:
    """Lightweight BERTScore-style fallback for offline tests.

    Real benchmark runs should install `bert-score`. This fallback is deterministic
    and useful for smoke tests where downloading transformer models is not wanted.
    """

    pred = set(tokenize(prediction))
    ref = set(tokenize(reference))
    if not pred or not ref:
        return 0.0
    overlap = len(pred & ref)
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def bertscore_f1(predictions: list[str], references: list[str], use_real_metric: bool = False) -> list[float]:
    if use_real_metric:  # pragma: no cover - optional dependency
        try:
            from bert_score import score
        except ImportError as exc:
            raise RuntimeError("Install evaluation dependencies with `pip install -e .[evaluation]`.") from exc
        _, _, f1 = score(predictions, references, lang="en", verbose=False)
        return [float(x) for x in f1]
    return [lexical_semantic_f1(p, r) for p, r in zip(predictions, references)]
