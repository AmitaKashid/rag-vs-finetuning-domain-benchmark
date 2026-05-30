from __future__ import annotations

import json
import platform
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class RunManifest:
    run_name: str
    config_path: str
    dataset_path: str
    git_commit: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    python_version: str = field(default_factory=platform.python_version)
    platform: str = field(default_factory=platform.platform)

    def to_dict(self) -> dict[str, str | None]:
        return {
            "run_name": self.run_name,
            "config_path": self.config_path,
            "dataset_path": self.dataset_path,
            "git_commit": self.git_commit,
            "created_at": self.created_at,
            "python_version": self.python_version,
            "platform": self.platform,
        }

    def write(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
