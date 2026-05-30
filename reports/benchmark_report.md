# Benchmark Report: RAG vs Fine-Tuning for Specialized Q&A

## Research question

Can a domain-specific Q&A system be adapted more effectively with retrieval-augmented generation or with parameter-efficient fine-tuning?

## Experimental setup

- Base model: Mistral 7B instruction model family
- Dataset size: 3,000 specialized Q&A examples
- Test set: 200 held-out questions
- RAG: FAISS retrieval over the training corpus, top-3 passages at inference
- Fine-tuning: QLoRA, 4-bit quantization, LoRA rank 8
- Metrics: ROUGE-L F1 and BERTScore F1
- Tracking: MLflow

## Main result

| Method | Test slice | ROUGE-L F1 | BERTScore F1 |
|---|---|---:|---:|
| RAG top-3 | In-domain | 0.43 | 0.82 |
| QLoRA rank-8 | In-domain | **0.51** | **0.87** |
| RAG top-3 | Out-of-distribution | **0.39** | **0.81** |
| QLoRA rank-8 | Out-of-distribution | 0.32 | 0.77 |

## Interpretation

Fine-tuning performed better when the test question followed the same distribution as training. The model learned recurring answer structure and domain-specific phrasing.

RAG generalized better when questions shifted outside the training distribution. In those cases, the retrieval layer helped recover relevant evidence even when the question wording was unfamiliar.

## Practical conclusion

Use fine-tuning when the target task is stable, repetitive, and behavior-oriented. Use RAG when knowledge changes often, answer traceability matters, or the system must remain robust to new questions without retraining.
