import pytest

from rag_vs_ft_benchmark.data.synthetic import generate_synthetic_domain_dataset
from rag_vs_ft_benchmark.evaluation.runner import PredictionRecord, evaluate_predictions


def test_evaluate_predictions_returns_summary():
    refs = generate_synthetic_domain_dataset(5, seed=4)
    preds = [PredictionRecord(id=row.id, prediction=row.answer, method="perfect") for row in refs]
    summary = evaluate_predictions(refs, preds, method="perfect")
    assert summary.count == 5
    assert summary.rouge_l_f1 == 1.0


def test_evaluate_predictions_rejects_unknown_ids():
    refs = generate_synthetic_domain_dataset(2, seed=4)
    preds = [PredictionRecord(id="missing", prediction="x", method="bad")]
    with pytest.raises(ValueError, match="unknown"):
        evaluate_predictions(refs, preds, method="bad")
