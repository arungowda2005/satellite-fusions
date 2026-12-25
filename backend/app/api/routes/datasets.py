"""Dataset overview, real spatial split analytics, download, extract & preprocessing job endpoints."""

from fastapi import APIRouter, HTTPException, Query

from backend.app.schemas.api_schemas import BuildCacheRequest, DownloadRequest
from backend.app.services.dataset_service import (
    get_cached_split_quality,
    get_datasets_overview,
    get_job_status,
    list_recent_jobs,
    list_splits,
    start_build_cache_job,
    start_download_job,
    start_extract_job,
)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.get("/overview")
def dataset_overview():
    return get_datasets_overview()


@router.get("/splits")
def get_splits():
    return {"splits": list_splits()}


@router.get("/quality")
def get_split_quality(split_file: str = Query(default="optimized_spatial_seed42_cell1.csv")):
    try:
        return get_cached_split_quality(split_file)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/download")
def trigger_download(req: DownloadRequest):
    try:
        return start_download_job(files=req.files, extract=req.extract, force=req.force)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.post("/extract")
def trigger_extract():
    try:
        return start_extract_job()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.post("/preprocess")
def trigger_preprocess(req: BuildCacheRequest):
    try:
        return start_build_cache_job(
            split_file=req.split_file,
            output_name=req.output_name,
            allow_nan_zero_fill=req.allow_nan_zero_fill,
            overwrite=req.overwrite,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get("/jobs")
def get_jobs(limit: int = Query(default=20, ge=1, le=100)):
    return {"jobs": list_recent_jobs(limit=limit)}


@router.get("/jobs/{job_id}")
def job_detail(job_id: str):
    job = get_job_status(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job
