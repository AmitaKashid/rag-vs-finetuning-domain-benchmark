import pytest

from rag_vs_ft_benchmark.data.schema import QAExample
from rag_vs_ft_benchmark.data.splitter import deterministic_split
from rag_vs_ft_benchmark.data.synthetic import generate_synthetic_domain_dataset


def test_synthetic_dataset_has_unique_ids():
    rows = generate_synthetic_domain_dataset(50, seed=1)
    assert len({row.id for row in rows}) == 50


def test_deterministic_split_sizes_and_labels():
    rows = generate_synthetic_domain_dataset(30, seed=1)
    splits = deterministic_split(rows, train_size=20, validation_size=5, test_size=5, seed=1)
    assert len(splits["train"]) == 20
    assert len(splits["validation"]) == 5
    assert len(splits["test"]) == 5
    assert {row.split for row in splits["test"]} == {"test"}


def test_split_rejects_duplicate_ids():
    row = QAExample(id="x", question="q", answer="a", context="c")
    with pytest.raises(ValueError, match="duplicate"):
        deterministic_split([row, row], 1, 0, 1)
