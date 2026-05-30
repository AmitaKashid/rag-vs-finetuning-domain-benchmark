# Methodology

This benchmark compares two adaptation strategies under controlled conditions.

## Controlled variables

Both methods use the same source dataset, train/validation/test split, and final test questions. The RAG corpus is built only from the training split. The fine-tuned model is trained only on the training split. This prevents test leakage and keeps the comparison fair.

## RAG configuration

The RAG baseline retrieves the top three passages for each test question. Top-k is intentionally small because the benchmark focuses on specialized Q&A, where excessive context can introduce distractors. The implementation supports a lightweight local vector index for CI and a FAISS-backed index for full benchmark runs.

## Fine-tuning configuration

The fine-tuning baseline uses QLoRA with a 4-bit quantized base model and rank-8 LoRA adapters. The goal is to adapt task behavior without performing full parameter fine-tuning.

## Metrics

ROUGE-L F1 measures longest-common-subsequence overlap and is useful for answer structure and wording. BERTScore F1 measures semantic similarity and is less sensitive to exact wording. The two metrics are interpreted together.

## Interpreting the result

The benchmark does not claim that RAG or fine-tuning is universally superior. It identifies where each approach is strongest: fine-tuning for stable in-domain behavior, RAG for freshness, transparency, and shifted queries.
