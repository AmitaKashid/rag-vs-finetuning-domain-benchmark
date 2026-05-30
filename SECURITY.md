# Security

This repository is a research benchmark and does not ship secrets, private data, or model credentials.

## Reporting a vulnerability

Please open a private security advisory or contact the maintainer directly if you find a vulnerability in scripts, dependency handling, or data processing.

## Handling datasets

Do not commit private, client-owned, patient, financial, or personally identifiable Q&A datasets to the repository. Use `.gitignore` paths under `data/private/` and `artifacts/` for local experiments.

## Model credentials

If you use gated Hugging Face models, authenticate through your local Hugging Face CLI or environment variables. Never commit tokens to Git.
