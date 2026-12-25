"""Shared persistent Area of Interest (AOI) endpoints connecting Satellite Explorer and Crop Recommendation."""

from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.database.db import get_db
from backend.app.database.models import ActiveAoi

router = APIRouter(prefix="/api/aoi", tags=["aoi"])


class SetAoiRequest(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    bbox: Optional[list[float]] = None
    polygon_geojson: Optional[dict[str, Any]] = None
    area_ha: Optional[float] = Field(default=None, ge=0.0)
    crs: str = Field(default="EPSG:4326")
    field_name: Optional[str] = None
    location_source: str = Field(default="manual_map_click")


def _serialize(row: ActiveAoi) -> dict:
    return {
        "lat": row.lat,
        "lon": row.lon,
        "bbox": row.bbox_json,
        "polygon_geojson": row.polygon_geojson,
        "area_ha": row.area_ha,
        "crs": row.crs,
        "field_name": row.field_name,
        "location_source": row.location_source,
        "selected_at": row.selected_at,
    }


@router.get("")
def get_active_aoi(db: Session = Depends(get_db)):
    row = db.get(ActiveAoi, 1)
    if not row:
        return {"has_aoi": False, "aoi": None}
    return {"has_aoi": True, "aoi": _serialize(row)}


@router.put("")
def set_active_aoi(req: SetAoiRequest, db: Session = Depends(get_db)):
    now_iso = datetime.now(timezone.utc).isoformat()
    row = db.get(ActiveAoi, 1)
    bbox = req.bbox if (req.bbox and len(req.bbox) == 4) else [
        round(max(-180.0, req.lon - 0.05), 5),
        round(max(-90.0, req.lat - 0.05), 5),
        round(min(180.0, req.lon + 0.05), 5),
        round(min(90.0, req.lat + 0.05), 5),
    ]
    if not row:
        row = ActiveAoi(
            id=1,
            lat=req.lat,
            lon=req.lon,
            bbox_json=bbox,
            polygon_geojson=req.polygon_geojson,
            area_ha=req.area_ha,
            crs=req.crs,
            field_name=req.field_name,
            location_source=req.location_source,
            selected_at=now_iso,
        )
        db.add(row)
    else:
        row.lat = req.lat
        row.lon = req.lon
        row.bbox_json = bbox
        row.polygon_geojson = req.polygon_geojson
        row.area_ha = req.area_ha
        row.crs = req.crs
        row.field_name = req.field_name
        row.location_source = req.location_source
        row.selected_at = now_iso
    db.commit()
    db.refresh(row)
    return {"has_aoi": True, "aoi": _serialize(row)}


@router.delete("")
def clear_active_aoi(db: Session = Depends(get_db)):
    row = db.get(ActiveAoi, 1)
    if row:
        db.delete(row)
        db.commit()
    return {"has_aoi": False, "aoi": None}
