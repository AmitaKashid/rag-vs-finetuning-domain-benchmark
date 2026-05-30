from __future__ import annotations

import random

from rag_vs_ft_benchmark.data.schema import QAExample

DOMAINS = [
    "clinical_quality",
    "insurance_policy",
    "energy_operations",
    "manufacturing_defects",
    "financial_compliance",
]

TOPICS = {
    "clinical_quality": ["triage review", "coding audit", "quality indicator", "case escalation"],
    "insurance_policy": ["claim exception", "coverage rule", "deductible handling", "fraud review"],
    "energy_operations": ["grid imbalance", "maintenance alert", "load forecast", "outage report"],
    "manufacturing_defects": ["root cause analysis", "batch deviation", "sensor drift", "inspection rule"],
    "financial_compliance": ["transaction review", "risk threshold", "audit trail", "reporting exception"],
}


def generate_synthetic_domain_dataset(examples: int = 3000, seed: int = 42) -> list[QAExample]:
    """Generate a deterministic domain Q&A dataset for reproducible demos.

    The data is synthetic by design: it gives the repository a runnable benchmark
    shape without embedding any private or client-owned data.
    """

    rng = random.Random(seed)
    rows: list[QAExample] = []
    for idx in range(examples):
        domain = rng.choice(DOMAINS)
        topic = rng.choice(TOPICS[domain])
        threshold = rng.choice([3, 5, 7, 10, 15, 30])
        unit = rng.choice(["minutes", "percent", "cases", "days", "events"])
        difficulty = "ood" if idx % 11 == 0 else "in_domain"
        rule_code = f"{domain[:3].upper()}-{idx % 37:02d}"
        context = (
            f"Policy {rule_code} for {domain.replace('_', ' ')} states that {topic} must be "
            f"reviewed when the observed value exceeds {threshold} {unit}. The responsible analyst "
            f"must document the trigger, compare it with the historical baseline, and escalate the "
            f"case if the deviation persists after the first review cycle."
        )
        if difficulty == "ood":
            question = (
                f"If a new scenario outside the standard workflow shows a persistent {topic} signal, "
                f"what evidence should the analyst check before deciding whether to escalate?"
            )
            answer = (
                f"The analyst should verify the trigger value, compare it with the historical baseline, "
                f"and check whether the deviation persists after the first review cycle before escalating."
            )
        else:
            question = f"When should {topic} be reviewed under policy {rule_code}?"
            answer = (
                f"{topic.capitalize()} should be reviewed when the observed value exceeds "
                f"{threshold} {unit}, followed by documented comparison with the historical baseline."
            )
        rows.append(
            QAExample(
                id=f"qa_{idx:05d}",
                question=question,
                answer=answer,
                context=context,
                domain=domain,
                difficulty=difficulty,
                source="synthetic_generator_v1",
            )
        )
    return rows
