"""Services for dataset inspection, quality reports, safe single-flight download/extract/build jobs.

Fixes Windows WinError 32 file-locking collisions via:
  - Process-level mutual exclusion per artifact/pipeline
  - Duplicate conflicting job rejection (raises RuntimeError -> HTTP 409)
  - Stale job recovery on backend startup (orphaned queued/running -> failed with reason)
  - Distinct states: queued | running | verifying | completed | failed | cancelled
  - Explicit `build_cache_eligibility` explaining exactly why Build Cache NPZ is enabled/disabled
"""

import importlib.util
import threading
import traceback
import uuid
from pathlib import Path
from typing import Optional

from backend.app.core.config import DEFAULT_CACHE_NPZ, DEFAULT_SPLIT_CSV, PROCESSED_DIR, RAW_DIR, REPO_ROOT, SPLITS_DIR
from backend.app.core.logging import get_logger
from backend.app.database.db import SessionLocal
from backend.app.database.models import DatasetRecord, DatasetVersion, ProcessingJob
from src.build_cache import build_cache
from src.dataset_quality import analyze_cache, analyze_split
from src.download_data import FILES, download_file, get_raw_status, safe_extract_tar

log = get_logger(__name__)

_split_cache: dict = {}
_job_lock = threading.Lock()


def get_cached_split_quality(split_file: str = "optimized_spatial_seed42_cell1.csv") -> dict:
    path = SPLITS_DIR / Path(split_file).name
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path.name}")
    key = (str(path), path.stat().st_mtime)
    if key not in _split_cache:
        _split_cache[key] = analyze_split(path, include_distances=True)
    return _split_cache[key]


def list_splits() -> list[dict]:
    items = []
    if SPLITS_DIR.is_dir():
        for p in sorted(SPLITS_DIR.glob("*.csv")):
            items.append({
                "name": p.name,
                "bytes": p.stat().st_size,
                "is_frozen": p.name == "optimized_spatial_seed42_cell1.csv",
            })
    return items


def _active_jobs_of_types(types: tuple[str, ...]) -> list[dict]:
    db = SessionLocal()
    try:
        rows = (
            db.query(ProcessingJob)
            .filter(ProcessingJob.job_type.in_(types), ProcessingJob.status.in_(("queued", "running", "verifying")))
            .all()
        )
        return [{"id": r.id, "job_type": r.job_type, "status": r.status} for r in rows]
    finally:
        db.close()


def _compute_build_cache_eligibility(raw_status: dict) -> dict:
    reasons = []
    active = _active_jobs_of_types(("download", "extract", "build_cache"))
    if active:
        reasons.append(f"Conflicting job already in progress: {active[0]['id']} ({active[0]['job_type']}, {active[0]['status']}).")
    if importlib.util.find_spec("h5py") is None:
        reasons.append("Python package `h5py` is not installed (`pip install h5py`).")
    if raw_status.get("h5_file_count", 0) == 0:
        if raw_status.get("raw_files", {}).get("features.tar.gz", {}).get("exists"):
            reasons.append("Archive `features.tar.gz` is present but not extracted yet. Click 'Extract Archive' first.")
        else:
            reasons.append("No extracted HDF5 files found in `features/arrays/`. Download and extract CropHarvest first.")
    return {
        "eligible": len(reasons) == 0,
        "reasons": reasons,
        "blocking_message": " ".join(reasons) if reasons else None,
        "h5py_installed": importlib.util.find_spec("h5py") is not None,
    }


def get_datasets_overview() -> dict:
    raw = get_raw_status(REPO_ROOT)
    quality = get_cached_split_quality(DEFAULT_SPLIT_CSV.name) if DEFAULT_SPLIT_CSV.is_file() else None
    cache_q = analyze_cache(DEFAULT_CACHE_NPZ)
    eligibility = _compute_build_cache_eligibility(raw)
    return {
        "raw_status": raw,
        "build_cache_eligibility": eligibility,
        "available_splits": list_splits(),
        "default_split_summary": {
            k: quality[k]
            for k in (
                "split_file", "total_samples", "n_classes", "classes",
                "n_datasets", "n_cells", "shared_cells", "leakage_free_cells",
                "split_counts", "split_pcts", "largest_test_dataset", "leakage_distances",
            )
            if quality and k in quality
        } if quality else None,
        "cache_quality": cache_q,
    }


def recover_stale_jobs():
    """Mark any orphaned queued/running/verifying jobs from a previous backend crash/restart as failed."""
    db = SessionLocal()
    try:
        stale = (
            db.query(ProcessingJob)
            .filter(ProcessingJob.status.in_(("queued", "running", "verifying")))
            .all()
        )
        for job in stale:
            job.status = "failed"
            job.error_text = "Job interrupted by backend restart before completion. Safe to retry."
            job.message = "Interrupted by backend restart — retry when ready."
        if stale:
            db.commit()
            log.info("Recovered %d stale background job(s).", len(stale))
    finally:
        db.close()


def seed_dataset_records():
    db = SessionLocal()
    try:
        ds = db.query(DatasetRecord).filter_by(name="CropHarvest").first()
        if not ds:
            ds = DatasetRecord(
                name="CropHarvest",
                source="Zenodo 7257688 (Tseng et al.)",
                description="Multi-temporal Sentinel-1 SAR (VV, VH) and Sentinel-2 optical (B2–B12) global crop classification dataset.",
                license="CC-BY-4.0",
            )
            db.add(ds)
            db.flush()

        ver_tag = "split_v1_seed42_cell1"
        if not db.query(DatasetVersion).filter_by(version_tag=ver_tag).first() and DEFAULT_SPLIT_CSV.is_file():
            db.add(DatasetVersion(
                dataset_id=ds.id,
                version_tag=ver_tag,
                split_file=DEFAULT_SPLIT_CSV.name,
                cache_path=str(DEFAULT_CACHE_NPZ) if DEFAULT_CACHE_NPZ.is_file() else None,
                n_samples=29749,
                n_classes=10,
                is_frozen=True,
                stats_json={"train": 20647, "val": 4518, "test": 4584, "cells": 174, "shared_cells": 0},
            ))
        db.commit()
    finally:
        db.close()


def _update_job(job_id: str, **fields):
    db = SessionLocal()
    try:
        job = db.get(ProcessingJob, job_id)
        if job:
            for k, v in fields.items():
                setattr(job, k, v)
            db.commit()
    finally:
        db.close()


def _guard_no_conflicting_job(types: tuple[str, ...], action_name: str):
    active = _active_jobs_of_types(types)
    if active:
        a = active[0]
        raise RuntimeError(
            f"Cannot start {action_name}: conflicting job '{a['id']}' ({a['job_type']}) is currently {a['status']}. "
            "Wait for it to finish to prevent Windows file-locking errors (WinError 32)."
        )


def start_download_job(files: list[str], extract: bool = True, force: bool = False) -> dict:
    with _job_lock:
        _guard_no_conflicting_job(("download", "extract", "build_cache"), "download/extract")
        job_id = f"dl_{uuid.uuid4().hex[:10]}"
        db = SessionLocal()
        try:
            db.add(ProcessingJob(
                id=job_id,
                job_type="download",
                status="queued",
                progress_pct=0.0,
                message="Queued CropHarvest download job.",
                payload_json={"files": files, "extract": extract, "force": force},
            ))
            db.commit()
        finally:
            db.close()

    def _run():
        try:
            _update_job(job_id, status="running", message="Verifying/downloading dataset files...")
            results = []
            total_steps = len(files) + (1 if extract and "features.tar.gz" in files else 0)
            for idx, name in enumerate(files):
                if name not in FILES:
                    raise ValueError(f"Unknown dataset file: {name}")

                def _cb(ev, _idx=idx, _name=name):
                    sub = float(ev.get("progress_pct") or 0.0) / 100.0
                    overall = round(((_idx + sub) / max(total_steps, 1)) * 100.0, 1)
                    _update_job(job_id, progress_pct=min(99.0, overall), message=f"{_name}: {ev.get('status')} ({ev.get('progress_pct', 0)}%)")

                results.append(download_file(name, FILES[name], dest_dir=RAW_DIR, progress_cb=_cb, force=force))

            extract_res = None
            raw_now = get_raw_status(REPO_ROOT)
            if extract and "features.tar.gz" in files:
                # Skip redundant extraction of 70k+ files if already extracted unless force=True
                if raw_now["h5_file_count"] >= 29749 and not force:
                    extract_res = {
                        "status": "already_extracted",
                        "h5_files_found": raw_now["h5_file_count"],
                    }
                    _update_job(
                        job_id,
                        status="verifying",
                        progress_pct=99.0,
                        message=f"Skipping redundant extraction — {raw_now['h5_file_count']:,} HDF5 files already verified on disk.",
                    )
                else:
                    archive = RAW_DIR / "features.tar.gz"
                    if archive.is_file():
                        def _ecb(ev):
                            base = len(files)
                            overall = round(((base + float(ev.get("progress_pct", 0)) / 100.0) / max(total_steps, 1)) * 100.0, 1)
                            _update_job(job_id, status="running", progress_pct=min(99.0, overall), message=f"Extracting HDF5 files: {ev.get('extracted')}/{ev.get('total')}")
                        extract_res = safe_extract_tar(archive, REPO_ROOT, progress_cb=_ecb)

            _update_job(job_id, status="verifying", progress_pct=99.5, message="Verifying extracted HDF5 files...")
            raw_after = get_raw_status(REPO_ROOT)
            if extract and "features.tar.gz" in files and raw_after["h5_file_count"] == 0:
                raise RuntimeError("Archive verified, but extraction produced 0 HDF5 files under features/arrays/.")

            _update_job(
                job_id,
                status="completed",
                progress_pct=100.0,
                message=f"Verified & extracted ({raw_after['h5_file_count']:,} HDF5 files found).",
                result_json={"files": results, "extraction": extract_res, "h5_file_count": raw_after["h5_file_count"]},
            )
        except Exception as exc:
            log.error("Download job %s failed:\n%s", job_id, traceback.format_exc())
            _update_job(job_id, status="failed", error_text=f"{type(exc).__name__}: {exc}", message=f"Failed: {exc}")

    threading.Thread(target=_run, daemon=True).start()
    return {"job_id": job_id, "status": "queued", "job_type": "download"}


def start_extract_job() -> dict:
    with _job_lock:
        _guard_no_conflicting_job(("download", "extract", "build_cache"), "extraction")
        archive = RAW_DIR / "features.tar.gz"
        if not archive.is_file():
            raise FileNotFoundError("Cannot extract: `data/raw/features.tar.gz` does not exist.")
        job_id = f"ext_{uuid.uuid4().hex[:10]}"
        db = SessionLocal()
        try:
            db.add(ProcessingJob(
                id=job_id,
                job_type="extract",
                status="queued",
                progress_pct=0.0,
                message="Queued safe extraction of features.tar.gz...",
            ))
            db.commit()
        finally:
            db.close()

    def _run():
        try:
            _update_job(job_id, status="running", message="Inspecting & safely extracting features.tar.gz...")
            res = safe_extract_tar(
                archive,
                REPO_ROOT,
                progress_cb=lambda ev: _update_job(
                    job_id,
                    progress_pct=min(99.0, float(ev.get("progress_pct", 0.0))),
                    message=f"Extracted {ev.get('extracted')}/{ev.get('total')} archive members",
                ),
            )
            _update_job(job_id, status="verifying", progress_pct=99.5, message="Verifying extracted HDF5 directory...")
            h5_count = get_raw_status(REPO_ROOT)["h5_file_count"]
            if h5_count == 0:
                raise RuntimeError("Extraction finished but zero HDF5 files found under features/arrays/.")
            _update_job(job_id, status="completed", progress_pct=100.0, message=f"Extracted {h5_count:,} verified HDF5 files.", result_json=res)
        except Exception as exc:
            log.error("Extract job %s failed:\n%s", job_id, traceback.format_exc())
            _update_job(job_id, status="failed", error_text=f"{type(exc).__name__}: {exc}", message=f"Failed: {exc}")

    threading.Thread(target=_run, daemon=True).start()
    return {"job_id": job_id, "status": "queued", "job_type": "extract"}


def start_build_cache_job(split_file: str, output_name: str, allow_nan_zero_fill: bool = False, overwrite: bool = False) -> dict:
    with _job_lock:
        _guard_no_conflicting_job(("download", "extract", "build_cache"), "cache build")
        raw = get_raw_status(REPO_ROOT)
        elig = _compute_build_cache_eligibility(raw)
        if not elig["eligible"]:
            raise ValueError(elig["blocking_message"])

        job_id = f"cache_{uuid.uuid4().hex[:10]}"
        split_path = SPLITS_DIR / Path(split_file).name
        out_path = PROCESSED_DIR / Path(output_name).name

        db = SessionLocal()
        try:
            db.add(ProcessingJob(
                id=job_id,
                job_type="build_cache",
                status="queued",
                progress_pct=0.0,
                message="Queued preprocessing cache build.",
                payload_json={"split_file": split_file, "output_name": output_name, "allow_nan_zero_fill": allow_nan_zero_fill},
            ))
            db.commit()
        finally:
            db.close()

    def _run():
        try:
            _update_job(job_id, status="running", message="Reading HDF5 arrays and computing train-only normalization...")
            report = build_cache(
                split_csv=split_path,
                feature_dir=REPO_ROOT / "features" / "arrays",
                out_path=out_path,
                allow_nan_zero_fill=allow_nan_zero_fill,
                overwrite=overwrite,
                progress_cb=lambda ev: _update_job(
                    job_id,
                    progress_pct=min(99.0, float(ev.get("progress_pct", 0.0))),
                    message=f"Processed {ev.get('processed'):,}/{ev.get('total'):,} HDF5 samples",
                ),
            )
            _update_job(job_id, status="verifying", progress_pct=99.5, message="Verifying generated NPZ cache integrity...")
            if not out_path.is_file() or out_path.stat().st_size == 0:
                raise RuntimeError("Cache build reported completion, but output NPZ file is missing or empty.")
            _update_job(
                job_id,
                status="completed",
                progress_pct=100.0,
                message=f"Verified NPZ cache saved ({report['n_samples']:,} samples, shape {report['shape']}).",
                result_json=report,
            )
        except Exception as exc:
            log.error("Build cache job %s failed:\n%s", job_id, traceback.format_exc())
            _update_job(job_id, status="failed", error_text=f"{type(exc).__name__}: {exc}", message=f"Failed: {exc}")

    threading.Thread(target=_run, daemon=True).start()
    return {"job_id": job_id, "status": "queued", "job_type": "build_cache"}


def get_job_status(job_id: str) -> Optional[dict]:
    db = SessionLocal()
    try:
        job = db.get(ProcessingJob, job_id)
        if not job:
            return None
        return {
            "id": job.id,
            "job_type": job.job_type,
            "status": job.status,
            "progress_pct": job.progress_pct,
            "message": job.message,
            "result": job.result_json,
            "error": job.error_text,
            "created_at": job.created_at.isoformat() if job.created_at else None,
            "updated_at": job.updated_at.isoformat() if job.updated_at else None,
        }
    finally:
        db.close()


def list_recent_jobs(limit: int = 20) -> list[dict]:
    db = SessionLocal()
    try:
        rows = db.query(ProcessingJob).order_by(ProcessingJob.created_at.desc()).limit(limit).all()
        return [
            {
                "id": j.id,
                "job_type": j.job_type,
                "status": j.status,
                "progress_pct": j.progress_pct,
                "message": j.message,
                "error": j.error_text,
                "created_at": j.created_at.isoformat() if j.created_at else None,
            }
            for j in rows
        ]
    finally:
        db.close()
