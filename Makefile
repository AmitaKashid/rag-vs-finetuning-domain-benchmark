.PHONY: install install-full test lint quickstart clean report

install:
	pip install -e ".[dev]"

install-full:
	pip install -e ".[dev,retrieval,training,evaluation,tracking]"

test:
	PYTHONPATH=src pytest -q

lint:
	ruff check src tests scripts

quickstart:
	python scripts/run_quickstart_benchmark.py --output results/quickstart_summary.json

report:
	python scripts/export_report.py --results results/reference_run_2025.json --output reports/generated_report.md

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__ outputs indexes artifacts mlruns
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
