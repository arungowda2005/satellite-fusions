"""Overview dashboard aggregate and research insights endpoints."""

import torch
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.core.config import DEFAULT_CACHE_NPZ, DEFAULT_SPLIT_CSV
from backend.app.database.db import get_db
from backend.app.database.models import ClassificationPrediction, ProcessingJob, TrainingExperiment
from backend.app.services.analytics_service import build_evaluation_summary, build_research_insights
from backend.app.services.dataset_service import get_cached_split_quality
from backend.app.services.model_service import discover_checkpoints
from backend.app.services.training_service import training_manager

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


@router.get("/overview")
def dashboard_overview(db: Session = Depends(get_db)):
    ckpts = discover_checkpoints()
    split_q = get_cached_split_quality(DEFAULT_SPLIT_CSV.name) if DEFAULT_SPLIT_CSV.is_file() else None
    eval_sum = build_evaluation_summary()

    recent_jobs = db.query(ProcessingJob).order_by(ProcessingJob.created_at.desc()).limit(5).all()
    recent_preds = db.query(ClassificationPrediction).order_by(ClassificationPrediction.created_at.desc()).limit(5).all()
    n_runs = db.query(TrainingExperiment).count()

    active_training = [j for j in training_manager.list_jobs() if j["status"] in ("queued", "running")]

    # Latest best validation macro-F1 across discovered checkpoints
    scored = [c for c in ckpts if c.get("best_val_macro_f1") is not None]
    best_ckpt = max(scored, key=lambda c: c["best_val_macro_f1"]) if scored else None

    return {
        "project_title": "Deep Learning-Based Missing-Aware Multi-Sensor Fusion for Agricultural Satellite Time-Series",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "cache_available": DEFAULT_CACHE_NPZ.is_file(),
        "split_available": DEFAULT_SPLIT_CSV.is_file(),
        "dataset_summary": {
            "total_samples": split_q["total_samples"] if split_q else 0,
            "n_classes": split_q["n_classes"] if split_q else 0,
            "n_datasets": split_q["n_datasets"] if split_q else 0,
            "n_cells": split_q["n_cells"] if split_q else 0,
            "shared_cells": split_q["shared_cells"] if split_q else 0,
            "split_counts": split_q["split_counts"] if split_q else {},
            "class_distribution": split_q["class_distribution"] if split_q else [],
        },
        "models_summary": {
            "total_checkpoints": sum(1 for c in ckpts if c["has_weights"]),
            "frozen_checkpoints": sum(1 for c in ckpts if c["has_weights"] and c["is_frozen"]),
            "total_records": len(ckpts),
            "best_val_model": {
                "id": best_ckpt["id"],
                "arch": best_ckpt["arch"],
                "best_val_macro_f1": round(float(best_ckpt["best_val_macro_f1"]), 4),
            } if best_ckpt else None,
            "active_training_jobs": len(active_training),
            "total_new_runs": n_runs,
        },
        "robustness_preview": eval_sum["validation_robustness_curves"],
        "recent_activities": (
            [
                {"type": "job", "label": f"{j.job_type} ({j.id})", "status": j.status, "timestamp": j.created_at.isoformat() if j.created_at else None}
                for j in recent_jobs
            ]
            + [
                {"type": "prediction", "label": f"{p.model_id} → {p.predicted_class} ({p.confidence:.2f})", "status": p.source_type, "timestamp": p.created_at.isoformat() if p.created_at else None}
                for p in recent_preds
            ]
        )[:8],
    }


@router.get("/insights")
def research_insights():
    return build_research_insights()
