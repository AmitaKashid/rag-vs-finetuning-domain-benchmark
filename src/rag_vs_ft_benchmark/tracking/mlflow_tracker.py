from __future__ import annotations

from pathlib import Path
from typing import Any


class MLflowTracker:
    """Small MLflow wrapper that degrades gracefully when MLflow is not installed."""

    def __init__(self, tracking_uri: str, experiment_name: str):
        self.enabled = False
        try:
            import mlflow
        except ImportError:
            self.mlflow = None
            return
        self.mlflow = mlflow
        self.mlflow.set_tracking_uri(tracking_uri)
        self.mlflow.set_experiment(experiment_name)
        self.enabled = True

    def log_run(self, run_name: str, params: dict[str, Any], metrics: dict[str, float], artifacts: list[str | Path] | None = None) -> None:
        if not self.enabled:
            return
        assert self.mlflow is not None
        with self.mlflow.start_run(run_name=run_name):
            self.mlflow.log_params(params)
            self.mlflow.log_metrics(metrics)
            for artifact in artifacts or []:
                self.mlflow.log_artifact(str(artifact))
