from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from rag_vs_ft_benchmark.data.schema import QAExample
from rag_vs_ft_benchmark.evaluation.bertscore import bertscore_f1
from rag_vs_ft_benchmark.evaluation.rouge import rouge_l_f1


@dataclass(frozen=True)
class PredictionRecord:
    id: str
    prediction: str
    method: str


@dataclass(frozen=True)
class EvaluationSummary:
    method: str
    count: int
    rouge_l_f1: float
    bertscore_f1: float

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "count": self.count,
            "rouge_l_f1": round(self.rouge_l_f1, 4),
            "bertscore_f1": round(self.bertscore_f1, 4),
        }


def evaluate_predictions(
    references: list[QAExample],
    predictions: list[PredictionRecord],
    method: str,
    use_real_bertscore: bool = False,
) -> EvaluationSummary:
    reference_map = {item.id: item for item in references}
    selected = [p for p in predictions if p.method == method]
    if not selected:
        raise ValueError(f"No predictions found for method={method}")

    missing = [p.id for p in selected if p.id not in reference_map]
    if missing:
        raise ValueError(f"Predictions refer to unknown ids: {missing[:5]}")

    pred_texts = [p.prediction for p in selected]
    ref_texts = [reference_map[p.id].answer for p in selected]
    rouge_scores = [rouge_l_f1(pred, ref) for pred, ref in zip(pred_texts, ref_texts)]
    bert_scores = bertscore_f1(pred_texts, ref_texts, use_real_metric=use_real_bertscore)
    return EvaluationSummary(
        method=method,
        count=len(selected),
        rouge_l_f1=mean(rouge_scores),
        bertscore_f1=mean(bert_scores),
    )


def group_by_difficulty(references: list[QAExample]) -> dict[str, list[QAExample]]:
    groups: dict[str, list[QAExample]] = {"in_domain": [], "ood": []}
    for item in references:
        groups.setdefault(item.difficulty, []).append(item)
    return groups
