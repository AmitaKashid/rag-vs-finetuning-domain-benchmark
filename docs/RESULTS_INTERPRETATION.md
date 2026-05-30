# Results interpretation

The reference results show a common adaptation pattern.

Fine-tuning improves in-domain scores because it learns the answer style, recurring terminology, and expected response form. This is useful when the domain is stable and the deployment requires consistent phrasing.

RAG is stronger on out-of-distribution questions because the model can consult retrievable evidence instead of relying only on behavior learned during training. This is useful when the knowledge base changes or when answers must be auditable.

The practical recommendation is often not binary. A strong production system may use RAG first, then add fine-tuning when evaluation shows repeated formatting, policy, or reasoning failures that retrieval alone cannot solve.
