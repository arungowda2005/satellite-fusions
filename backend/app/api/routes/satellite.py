"""Open satellite STAC search, SSL/catalog diagnostics, real imagery proxy, geocoding, and saved regions."""

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from backend.app.database.db import get_db
from backend.app.database.models import GeographicRegion, SatelliteAcquisition
from backend.app.satellite.client import (
    PROVIDER_CONFIGS,
    fetch_imagery_bytes,
    forward_geocode,
    reverse_geocode,
    run_catalog_diagnostics,
    search_satellite_observations,
)
from backend.app.schemas.api_schemas import (
    GeocodeQueryRequest,
    ReverseGeocodeRequest,
    SatelliteSearchRequest,
)

router = APIRouter(prefix="/api/satellite", tags=["satellite"])


@router.get("/providers")
def list_providers():
    return {
        "providers": [
            {
                "id": k,
                "name": v["name"],
                "collections": v["collections"],
                "requires_auth": v["requires_auth"],
                "supports_dynamic_imagery": v["supports_dynamic_imagery"],
            }
            for k, v in PROVIDER_CONFIGS.items()
        ]
    }


@router.get("/diagnostics")
def catalog_diagnostics():
    return run_catalog_diagnostics()


@router.get("/imagery")
def proxy_satellite_imagery(url: str = Query(..., description="Allowlisted public STAC imagery URL")):
    try:
        img_bytes, content_type = fetch_imagery_bytes(url)
        return Response(
            content=img_bytes,
            media_type=content_type,
            headers={
                "Content-Length": str(len(img_bytes)),
                "Cache-Control": "public, max-age=3600",
                "X-Image-Verified": "true",
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Imagery retrieval/decode failed: {type(exc).__name__}: {exc}")


@router.post("/search")
def search_observations(req: SatelliteSearchRequest, db: Session = Depends(get_db)):
    result = search_satellite_observations(
        lat=req.lat,
        lon=req.lon,
        buffer_deg=req.buffer_deg,
        bbox=req.bbox,
        start_date=req.start_date,
        end_date=req.end_date,
        max_cloud_cover=req.max_cloud_cover,
        sensors=req.sensors,
        provider=req.provider,
        limit=req.limit,
    )

    if req.save_region or result["items"]:
        region = None
        if req.save_region:
            region = GeographicRegion(
                name=req.region_name or f"Field ({req.lat:.4f}, {req.lon:.4f})",
                lat=req.lat,
                lon=req.lon,
                bbox_json=result["query"].get("bbox", []),
                polygon_geojson=req.polygon_geojson,
                area_ha=req.area_ha,
                source="user_selected",
            )
            db.add(region)
            db.flush()
            result["saved_region_id"] = region.id

        for item in result["items"][:25]:
            exists = db.query(SatelliteAcquisition).filter_by(
                provider=item["provider"], item_id=item["item_id"]
            ).first()
            if not exists:
                db.add(SatelliteAcquisition(
                    region_id=region.id if region else None,
                    provider=item["provider"],
                    collection=item["collection"],
                    item_id=item["item_id"],
                    sensor=item["sensor"],
                    acquired_at=item["acquired_at"],
                    processed_at=item.get("processed_at"),
                    cloud_cover_pct=item.get("cloud_cover_pct"),
                    bbox_json=item.get("bbox", []),
                    bands_json=item.get("bands", []),
                    metadata_json={
                        "platform": item.get("platform"),
                        "processing_level": item.get("processing_level"),
                        "polarizations": item.get("polarizations"),
                        "imagery_layers": item.get("imagery_layers"),
                    },
                ))
        db.commit()

    return result


@router.post("/reverse-geocode")
def do_reverse_geocode(req: ReverseGeocodeRequest):
    return reverse_geocode(req.lat, req.lon)


@router.post("/geocode")
def do_forward_geocode(req: GeocodeQueryRequest):
    return forward_geocode(req.query)


@router.get("/regions")
def list_regions(db: Session = Depends(get_db)):
    rows = db.query(GeographicRegion).order_by(GeographicRegion.created_at.desc()).limit(50).all()
    return {
        "regions": [
            {
                "id": r.id,
                "name": r.name,
                "lat": r.lat,
                "lon": r.lon,
                "bbox": r.bbox_json,
                "polygon_geojson": r.polygon_geojson,
                "area_ha": r.area_ha,
                "source": r.source,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    }


@router.get("/acquisitions")
def list_saved_acquisitions(limit: int = Query(default=40, ge=1, le=200), db: Session = Depends(get_db)):
    rows = db.query(SatelliteAcquisition).order_by(SatelliteAcquisition.acquired_at.desc()).limit(limit).all()
    return {
        "acquisitions": [
            {
                "id": a.id,
                "provider": a.provider,
                "collection": a.collection,
                "item_id": a.item_id,
                "sensor": a.sensor,
                "acquired_at": a.acquired_at,
                "processed_at": a.processed_at,
                "cloud_cover_pct": a.cloud_cover_pct,
                "bands": a.bands_json,
            }
            for a in rows
        ]
    }
