from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from rag_vs_ft_benchmark.data.schema import QAExample


def load_jsonl(path: str | Path) -> list[QAExample]:
    examples: list[QAExample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                examples.append(QAExample.from_dict(json.loads(line)))
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"Invalid JSONL row at {path}:{line_number}: {exc}") from exc
    return examples


def write_jsonl(path: str | Path, rows: Iterable[QAExample | dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            payload = row.to_dict() if isinstance(row, QAExample) else row
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def write_json(path: str | Path, payload: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
