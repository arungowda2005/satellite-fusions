"""Model architecture registry, checkpoint discovery, and validation sample metadata."""

from fastapi import APIRouter, Query

from backend.app.services.model_service import discover_checkpoints, get_validation_samples_info
from src.models import list_architectures

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("")
def get_models():
    return {
        "architectures": list_architectures(),
        "checkpoints": discover_checkpoints(),
    }


@router.get("/architectures")
def get_architectures():
    return {"architectures": list_architectures()}


@router.get("/checkpoints")
def get_checkpoints():
    return {"checkpoints": discover_checkpoints()}


@router.get("/val-samples")
def get_val_samples(limit: int = Query(default=50, ge=1, le=500)):
    return get_validation_samples_info(limit=limit)
