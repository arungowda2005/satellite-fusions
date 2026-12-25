"""Crop Recommendation endpoints (distinct from satellite Crop Classification)."""

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.database.db import get_db
from backend.app.database.models import RecommendationRecord
from backend.app.services.recommendation_service import recommend_crops

router = APIRouter(prefix="/api/recommendations", tags=["recommendations"])


class CropRecommendationRequest(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    season: str = Field(default="auto")
    water_availability: str = Field(default="moderate", pattern="^(low|moderate|high)$")
    year: int = Field(default=2024, ge=2015, le=2025)
    save_record: bool = True


@router.post("/analyze")
def analyze_recommendations(req: CropRecommendationRequest, db: Session = Depends(get_db)):
    res = recommend_crops(
        lat=req.lat,
        lon=req.lon,
        season=req.season,
        water_availability=req.water_availability,
        year=req.year,
    )
    if req.save_record and res["status"] == "ok":
        db.add(RecommendationRecord(
            lat=req.lat,
            lon=req.lon,
            season=req.season,
            water_availability=req.water_availability,
            climate_json=res["climate"],
            soil_json=res["soil"],
            recommendations_json=res["recommendations"],
            warnings_json=res["warnings"],
        ))
        db.commit()
    return res


@router.get("/history")
def recommendation_history(limit: int = Query(default=15, ge=1, le=100), db: Session = Depends(get_db)):
    rows = db.query(RecommendationRecord).order_by(RecommendationRecord.created_at.desc()).limit(limit).all()
    return {
        "records": [
            {
                "id": r.id,
                "lat": r.lat,
                "lon": r.lon,
                "season": r.season,
                "water_availability": r.water_availability,
                "top_crop": r.recommendations_json[0]["crop"] if r.recommendations_json else None,
                "top_score": r.recommendations_json[0]["suitability_score"] if r.recommendations_json else None,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    }
