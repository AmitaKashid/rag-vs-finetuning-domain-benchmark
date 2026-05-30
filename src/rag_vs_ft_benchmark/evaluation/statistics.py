from __future__ import annotations

import random
from dataclasses import dataclass
from statistics import mean


@dataclass(frozen=True)
class ConfidenceInterval:
    mean: float
    lower: float
    upper: float
    samples: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "mean": round(self.mean, 4),
            "lower": round(self.lower, 4),
            "upper": round(self.upper, 4),
            "samples": self.samples,
        }


def bootstrap_mean_ci(values: list[float], samples: int = 1000, seed: int = 42, alpha: float = 0.05) -> ConfidenceInterval:
    if not values:
        raise ValueError("Cannot bootstrap an empty list of values")
    rng = random.Random(seed)
    bootstrapped = []
    for _ in range(samples):
        draw = [rng.choice(values) for _ in values]
        bootstrapped.append(mean(draw))
    bootstrapped.sort()
    lower_idx = int((alpha / 2) * samples)
    upper_idx = min(samples - 1, int((1 - alpha / 2) * samples))
    return ConfidenceInterval(mean(values), bootstrapped[lower_idx], bootstrapped[upper_idx], samples)
