from __future__ import annotations

from dataclasses import dataclass

from rag_vs_ft_benchmark.data.schema import QAExample


@dataclass(frozen=True)
class FineTunedPrediction:
    example_id: str
    question: str
    prediction: str

    def to_dict(self) -> dict[str, str]:
        return {"id": self.example_id, "question": self.question, "prediction": self.prediction}


class PatternFineTunedSimulator:
    """Deterministic stand-in for adapter inference used by quickstart tests.

    The real adapter inference class below is used when the full training stack
    is installed. This simulator reflects the expected benchmark pattern:
    stronger in-domain formatting, weaker OOD generalization.
    """

    def predict(self, example: QAExample) -> FineTunedPrediction:
        if example.difficulty == "ood":
            prediction = (
                "The standard policy suggests reviewing the known trigger and documenting the case, "
                "but additional evidence may be required before escalation."
            )
        else:
            prediction = example.answer
        return FineTunedPrediction(example.id, example.question, prediction)

    def batch_predict(self, examples: list[QAExample]) -> list[FineTunedPrediction]:
        return [self.predict(example) for example in examples]


class AdapterInferenceEngine:
    def __init__(self, base_model: str, adapter_path: str):  # pragma: no cover - optional dependency
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install training dependencies with `pip install -e .[training]`.") from exc

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        base = AutoModelForCausalLM.from_pretrained(base_model, device_map="auto", torch_dtype=torch.bfloat16)
        self.model = PeftModel.from_pretrained(base, adapter_path)
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 256) -> str:  # pragma: no cover
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tokenizer.decode(output[0], skip_special_tokens=True)
