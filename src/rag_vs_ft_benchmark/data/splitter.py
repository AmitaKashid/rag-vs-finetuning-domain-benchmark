from __future__ import annotations

import random
from dataclasses import replace

from rag_vs_ft_benchmark.data.schema import QAExample


def deterministic_split(
    examples: list[QAExample],
    train_size: int,
    validation_size: int,
    test_size: int,
    seed: int = 42,
) -> dict[str, list[QAExample]]:
    """Create reproducible train/validation/test splits.

    The split function is intentionally strict. A benchmark should fail early if the
    dataset is too small or if examples do not have stable identifiers.
    """

    requested = train_size + validation_size + test_size
    if len(examples) < requested:
        raise ValueError(f"Need at least {requested} examples, received {len(examples)}")

    ids = [item.id for item in examples]
    if len(ids) != len(set(ids)):
        raise ValueError("Dataset contains duplicate example ids")

    rng = random.Random(seed)
    shuffled = list(examples)
    rng.shuffle(shuffled)

    train = [replace(x, split="train") for x in shuffled[:train_size]]
    validation = [replace(x, split="validation") for x in shuffled[train_size:train_size + validation_size]]
    test = [replace(x, split="test") for x in shuffled[train_size + validation_size:requested]]
    return {"train": train, "validation": validation, "test": test}
