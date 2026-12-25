"""Experiment tracker endpoints combining frozen metadata records and new DB-backed training runs."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.database.db import get_db
from backend.app.database.models import TrainingExperiment
from backend.app.services.model_service import discover_checkpoints
from src.mlflow_utils import is_mlflow_available

router = APIRouter(prefix="/api/experiments", tags=["experiments"])


@router.get("")
def list_experiments(db: Session = Depends(get_db)):
    frozen_and_disk = discover_checkpoints()
    db_exps = db.query(TrainingExperiment).order_by(TrainingExperiment.created_at.desc()).limit(100).all()
    db_rows = [
        {
            "id": e.id,
            "mlflow_run_id": e.mlflow_run_id,
            "arch": e.architecture_id,
            "dataset_version": e.dataset_version,
            "seed": e.seed,
            "status": e.status,
            "device": e.device,
            "config": e.config_json,
            "history": e.history_json,
            "val": e.val_metrics_json,
            "best_epoch": e.best_epoch,
            "best_val_macro_f1": e.best_val_macro_f1,
            "duration_s": e.duration_s,
            "checkpoint_path": e.checkpoint_path,
            "is_frozen": e.is_frozen,
            "created_at": e.created_at.isoformat() if e.created_at else None,
        }
        for e in db_exps
    ]
    return {
        "mlflow_installed": is_mlflow_available(),
        "frozen_and_checkpoint_experiments": frozen_and_disk,
        "training_runs": db_rows,
    }
