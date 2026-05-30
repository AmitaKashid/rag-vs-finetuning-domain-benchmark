from pathlib import Path

from rag_vs_ft_benchmark.analysis.tradeoff import recommend_adaptation_strategy
from rag_vs_ft_benchmark.data.schema import QAExample
from rag_vs_ft_benchmark.data.synthetic import generate_synthetic_domain_dataset
from rag_vs_ft_benchmark.data.validation import validate_dataset
from rag_vs_ft_benchmark.evaluation.statistics import bootstrap_mean_ci
from rag_vs_ft_benchmark.tracking.run_manifest import RunManifest


def test_validate_dataset_reports_valid_synthetic_data():
    report = validate_dataset(generate_synthetic_domain_dataset(25, seed=5))
    assert report.total_examples == 25
    assert report.is_valid is True
    assert report.ood_examples > 0


def test_validate_dataset_detects_duplicate_ids():
    item = QAExample(id="same", question="q", answer="a", context="c")
    report = validate_dataset([item, item])
    assert report.duplicate_ids == 1
    assert report.is_valid is False


def test_bootstrap_mean_ci_returns_ordered_interval():
    ci = bootstrap_mean_ci([0.2, 0.4, 0.6, 0.8], samples=100, seed=1)
    assert ci.lower <= ci.mean <= ci.upper
    assert ci.samples == 100


def test_tradeoff_recommends_rag_for_citations():
    rec = recommend_adaptation_strategy(
        knowledge_changes_frequently=False,
        requires_citations=True,
        stable_answer_format=True,
        strict_latency_budget=True,
    )
    assert rec.preferred_method == "RAG"


def test_run_manifest_writes_json(tmp_path: Path):
    manifest = RunManifest(run_name="smoke", config_path="configs/benchmark.yaml", dataset_path="data/sample.jsonl")
    output = tmp_path / "manifest.json"
    manifest.write(output)
    assert output.exists()
    assert "smoke" in output.read_text()
