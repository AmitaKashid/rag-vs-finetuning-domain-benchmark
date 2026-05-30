from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AdaptationRecommendation:
    preferred_method: str
    reason: str
    risk: str

    def to_markdown(self) -> str:
        return f"**Prefer {self.preferred_method}.** {self.reason} Risk: {self.risk}"


def recommend_adaptation_strategy(
    knowledge_changes_frequently: bool,
    requires_citations: bool,
    stable_answer_format: bool,
    strict_latency_budget: bool,
) -> AdaptationRecommendation:
    """Map project constraints to an adaptation recommendation.

    This rule-based helper is deliberately simple because it is meant to make the
    benchmark conclusion operational for project planning discussions.
    """

    if knowledge_changes_frequently or requires_citations:
        return AdaptationRecommendation(
            preferred_method="RAG",
            reason="The task benefits from externalized knowledge, source inspection, and fast corpus updates without retraining.",
            risk="Retrieval quality becomes the main failure mode, so chunking and evaluation must be monitored.",
        )
    if stable_answer_format and strict_latency_budget:
        return AdaptationRecommendation(
            preferred_method="fine-tuning",
            reason="The task has stable behavior and can benefit from internalized format learning with a shorter inference path.",
            risk="The adapter may overfit and will need retraining when the domain changes.",
        )
    if stable_answer_format:
        return AdaptationRecommendation(
            preferred_method="fine-tuning or hybrid",
            reason="Fine-tuning can teach recurring response behavior, but RAG may still be needed for freshness and auditability.",
            risk="A pure fine-tuned model may answer confidently without evidence.",
        )
    return AdaptationRecommendation(
        preferred_method="RAG",
        reason="The constraints do not justify training complexity, and retrieval offers a safer first baseline.",
        risk="If retrieval recall is low, answers will be incomplete or poorly grounded.",
    )
