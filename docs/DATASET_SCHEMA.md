# Dataset schema

Input datasets are JSONL files. Each line represents one Q&A example.

```json
{
  "id": "qa_00001",
  "question": "When should the case be escalated?",
  "answer": "The case should be escalated when the deviation persists after review.",
  "context": "Policy text or source evidence used by the RAG corpus.",
  "domain": "insurance_policy",
  "difficulty": "in_domain",
  "source": "internal_benchmark"
}
```

## Required fields

- `id`: stable unique identifier
- `question`: user-facing question
- `answer`: reference answer
- `context`: source text used for retrieval

## Optional fields

- `domain`: domain or subdomain label
- `difficulty`: `in_domain` or `ood`
- `source`: provenance label

Never commit confidential or personally identifiable data to the repository.
