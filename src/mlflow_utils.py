"""Optional local MLflow tracking helper with graceful JSON-file fallback."""

import json
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
MLRUNS_DIR = ROOT / "mlruns"


def is_mlflow_available() -> bool:
    try:
        import mlflow  # noqa: F401
        return True
    except ImportError:
        return False


class LocalExperimentTracker:
    """Logs runs to local MLflow (`./mlruns`) when installed, otherwise persists run metadata cleanly as JSON."""

    def __init__(self, experiment_name: str = "satellite-fusion", tracking_uri: Optional[str] = None):
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri or MLRUNS_DIR.resolve().as_uri()
        self.use_mlflow = is_mlflow_available()
        self._run = None
        self.run_id = None

    def start(self, run_name: str, params: dict):
        if self.use_mlflow:
            import mlflow
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)
            self._run = mlflow.start_run(run_name=run_name)
            self.run_id = self._run.info.run_id
            mlflow.log_params({k: str(v) for k, v in params.items()})
        else:
            self.run_id = run_name
        return self.run_id

    def log_metrics(self, metrics: dict, step: Optional[int] = None):
        if self.use_mlflow and self._run is not None:
            import mlflow
            clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
            if clean:
                mlflow.log_metrics(clean, step=step)

    def log_artifact(self, path: Path):
        if self.use_mlflow and self._run is not None and Path(path).is_file():
            import mlflow
            mlflow.log_artifact(str(path))

    def end(self, status: str = "FINISHED", summary_path: Optional[Path] = None, summary: Optional[dict] = None):
        if summary_path and summary is not None:
            Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
            Path(summary_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if self.use_mlflow and self._run is not None:
            import mlflow
            mlflow.end_run(status=status)
            self._run = None
