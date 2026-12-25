"""Health, runtime hardware, real DB ping, ML readiness, and external SSL/service status."""

import torch
from fastapi import APIRouter, Response
from sqlalchemy import text

from backend.app.core.config import DEFAULT_CACHE_NPZ, DEFAULT_SPLIT_CSV
from backend.app.core.ssl_setup import get_ssl_diagnostics
from backend.app.database.db import db_backend_info, engine
from backend.app.services.model_service import discover_checkpoints
from src.mlflow_utils import is_mlflow_available

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health_check(response: Response):
    # Real database connectivity check
    db_ok = False
    db_error = None
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        db_ok = True
    except Exception as exc:
        db_error = f"{type(exc).__name__}: {exc}"

    ckpts = discover_checkpoints()
    n_weights = sum(1 for c in ckpts if c["has_weights"])
    ssl_info = get_ssl_diagnostics()

    overall_ok = db_ok and DEFAULT_SPLIT_CSV.is_file() and n_weights > 0
    if not db_ok:
        response.status_code = 503

    return {
        "status": "ok" if overall_ok else ("degraded" if db_ok else "error"),
        "service": "AgriSat Fusion Intelligence Platform API",
        "version": "2.0.0",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "database": {
            **db_backend_info(),
            "connected": db_ok,
            "error": db_error,
        },
        "ml_status": {
            "torch_available": True,
            "cuda_available": torch.cuda.is_available(),
            "checkpoints_with_weights": n_weights,
            "total_checkpoint_records": len(ckpts),
            "split_available": DEFAULT_SPLIT_CSV.is_file(),
            "cache_available": DEFAULT_CACHE_NPZ.is_file(),
            "mlflow_installed": is_mlflow_available(),
        },
        "external_services": {
            "truststore_active": ssl_info["truststore_active"],
            "verify_disabled": ssl_info["verify_disabled"],
            "note": "Use GET /api/satellite/diagnostics for live upstream STAC/climate/soil probes.",
        },
        # Top-level convenience fields kept for existing frontend bindings
        "mlflow_installed": is_mlflow_available(),
        "split_available": DEFAULT_SPLIT_CSV.is_file(),
        "cache_available": DEFAULT_CACHE_NPZ.is_file(),
        "checkpoints_with_weights": n_weights,
        "total_checkpoint_records": len(ckpts),
    }
