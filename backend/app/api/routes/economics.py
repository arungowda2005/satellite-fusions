"""Crop Cost & Economic Analysis endpoints (INR, Indian agriculture)."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.database.db import get_db
from backend.app.database.models import EconomicAnalysisRecord
from backend.app.services.economics_service import calculate_crop_economics, get_msp_catalog

router = APIRouter(prefix="/api/economics", tags=["economics"])


class EconomicsRequest(BaseModel):
    crop: str = Field(..., min_length=1, max_length=100)
    region: str = Field(default="India", max_length=150)
    area_acres: float = Field(default=1.0, gt=0.0, le=10000.0)
    seed_cost: float = Field(..., ge=0.0)
    fertilizer_cost: float = Field(..., ge=0.0)
    irrigation_cost: float = Field(..., ge=0.0)
    labour_cost: float = Field(..., ge=0.0)
    pesticide_cost: float = Field(..., ge=0.0)
    machinery_cost: float = Field(..., ge=0.0)
    other_cost: float = Field(default=0.0, ge=0.0)
    expected_yield_qtl_per_acre: float = Field(..., gt=0.0, le=1000.0)
    selling_price_inr_per_qtl: Optional[float] = Field(default=None, ge=0.0)
    save_record: bool = True


@router.get("/msp-reference")
def msp_reference():
    return get_msp_catalog()


@router.post("/calculate")
def calculate_economics(req: EconomicsRequest, db: Session = Depends(get_db)):
    try:
        res = calculate_crop_economics(
            crop=req.crop,
            region=req.region,
            area_acres=req.area_acres,
            seed_cost=req.seed_cost,
            fertilizer_cost=req.fertilizer_cost,
            irrigation_cost=req.irrigation_cost,
            labour_cost=req.labour_cost,
            pesticide_cost=req.pesticide_cost,
            machinery_cost=req.machinery_cost,
            other_cost=req.other_cost,
            expected_yield_qtl_per_acre=req.expected_yield_qtl_per_acre,
            selling_price_inr_per_qtl=req.selling_price_inr_per_qtl,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if req.save_record:
        db.add(EconomicAnalysisRecord(
            crop=res["crop"],
            region=res["region"],
            area_acres=res["area_acres"],
            total_cost_inr=res["total_cultivation_cost_inr"],
            gross_revenue_inr=res["estimated_gross_revenue_inr"],
            net_return_inr=res["estimated_net_return_inr"],
            bc_ratio=res["benefit_cost_ratio"],
            inputs_json=req.model_dump(),
        ))
        db.commit()
    return res


@router.get("/history")
def economics_history(limit: int = Query(default=20, ge=1, le=100), db: Session = Depends(get_db)):
    rows = db.query(EconomicAnalysisRecord).order_by(EconomicAnalysisRecord.created_at.desc()).limit(limit).all()
    return {
        "records": [
            {
                "id": r.id,
                "crop": r.crop,
                "region": r.region,
                "area_acres": r.area_acres,
                "total_cost_inr": r.total_cost_inr,
                "gross_revenue_inr": r.gross_revenue_inr,
                "net_return_inr": r.net_return_inr,
                "bc_ratio": r.bc_ratio,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    }
