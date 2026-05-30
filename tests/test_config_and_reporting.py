from rag_vs_ft_benchmark.config import load_config
from rag_vs_ft_benchmark.reporting import render_benchmark_report


def test_load_config_reads_benchmark_yaml():
    cfg = load_config("configs/benchmark.yaml")
    assert cfg.rag.top_k == 3
    assert cfg.finetuning.lora_rank == 8


def test_render_report_contains_metrics_table():
    payload = {
        "metrics": [
            {"method": "RAG", "slice": "test", "rouge_l_f1": 0.4, "bertscore_f1": 0.8, "latency_seconds": 1.2}
        ],
        "finding": "RAG is useful when grounding matters.",
    }
    report = render_benchmark_report(payload)
    assert "| RAG | test | 0.40 | 0.80 | 1.20s |" in report
    assert "RAG is useful" in report
