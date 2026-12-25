"""Real PyTorch crop classification endpoints (JSON arrays, validation samples, and file upload)."""

import json

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from sqlalchemy.orm import Session

from backend.app.database.db import get_db
from backend.app.database.models import ClassificationPrediction
from backend.app.satellite.features import parse_uploaded_features
from backend.app.schemas.api_schemas import PredictFeatureRequest
from backend.app.services.model_service import run_inference

router = APIRouter(prefix="/api/inference", tags=["inference"])


@router.get("/template.csv")
def download_csv_template():
    """Return a blank header-only (12x13) CSV schema template documenting exact band order (no fake data)."""
    header = "VV,VH,B2,B3,B4,B5,B6,B7,B8,B8A,B9,B11,B12\n"
    comment = "# Provide exactly 12 numeric rows corresponding to 12 temporal observations in the band order above.\n"
    return Response(
        content=header + comment,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="satellite_fusion_12x13_template.csv"'},
    )


@router.post("/predict")
def predict_json(req: PredictFeatureRequest):
    try:
        return run_inference(
            features=req.features,
            val_sample_index=req.val_sample_index,
            mask=req.mask,
            scenario=req.scenario,
            mask_seed=req.mask_seed,
            model_ids=req.model_ids,
            normalize_input=req.normalize_input,
            temperature=req.temperature,
            source_type=req.source_type,
            metadata=req.metadata,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except (ValueError, IndexError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/predict-file")
async def predict_file(
    file: UploadFile = File(...),
    scenario: str = Form(default="complete"),
    mask_json: str = Form(default=""),
    model_ids_json: str = Form(default=""),
    normalize_input: bool = Form(default=True),
    temperature: float = Form(default=1.0),
):
    try:
        raw_bytes = await file.read()
        arr, parsed_mask, parse_meta = parse_uploaded_features(file.filename or "upload.csv", raw_bytes)
        override_mask = json.loads(mask_json) if mask_json.strip() else (parsed_mask.tolist() if parsed_mask is not None else None)
        model_ids = json.loads(model_ids_json) if model_ids_json.strip() else None
        return run_inference(
            features=arr.tolist(),
            mask=override_mask,
            scenario=scenario,
            model_ids=model_ids,
            normalize_input=normalize_input,
            temperature=temperature,
            source_type="uploaded_feature",
            metadata=parse_meta,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/history")
def prediction_history(limit: int = Query(default=25, ge=1, le=200), db: Session = Depends(get_db)):
    rows = db.query(ClassificationPrediction).order_by(ClassificationPrediction.created_at.desc()).limit(limit).all()
    return {
        "predictions": [
            {
                "id": p.id,
                "source_type": p.source_type,
                "model_id": p.model_id,
                "predicted_class": p.predicted_class,
                "true_class": p.true_class,
                "confidence": round(float(p.confidence), 4),
                "uncertainty_entropy": round(float(p.uncertainty_entropy), 4),
                "s1_available_pct": p.s1_available_pct,
                "s2_available_pct": p.s2_available_pct,
                "created_at": p.created_at.isoformat() if p.created_at else None,
            }
            for p in rows
        ]
    }
