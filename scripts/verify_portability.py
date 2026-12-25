#!/usr/bin/env python3
"""Clean-environment portability & integrity verifier for AgriSat Fusion."""

import os
from pathlib import Path
import re
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _check(name: str, fn):
    try:
        detail = fn()
        print(f"  [PASS] {name}" + (f" — {detail}" if detail else ""))
        return True
    except Exception as exc:
        print(f"  [FAIL] {name} — {type(exc).__name__}: {exc}")
        return False


def main():
    print("=" * 68)
    print("  AgriSat Fusion — Clean Portability Verification")
    print("=" * 68)
    results = []

    def check_no_hardcoded_paths():
        bad = []
        pattern = re.compile(r"C:\\Users\\|/content/drive/MyDrive", re.IGNORECASE)
        for folder in ("backend", "src", "frontend/src"):
            d = REPO_ROOT / folder
            if not d.is_dir():
                continue
            for p in d.rglob("*"):
                if p.suffix not in (".py", ".js", ".jsx"):
                    continue
                txt = p.read_text(encoding="utf-8", errors="ignore")
                if pattern.search(txt):
                    bad.append(str(p.relative_to(REPO_ROOT)))
        if bad:
            raise AssertionError(f"Hardcoded machine paths found in: {bad}")
        return "0 hardcoded laptop/Colab paths in backend/, src/, frontend/src/"

    def check_app_import():
        from backend.app.main import app
        return f"FastAPI app loaded ({len(app.routes)} routes)"

    def check_isolated_sqlite_and_aoi_persist():
        import gc
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_path = Path(tmp) / "nested" / "test_platform.db"
            db_url = f"sqlite:///{db_path.as_posix()}"
            from sqlalchemy import create_engine
            from sqlalchemy.orm import sessionmaker
            from backend.app.database.models import ActiveAoi, Base

            eng = create_engine(db_url, connect_args={"check_same_thread": False})
            try:
                db_path.parent.mkdir(parents=True, exist_ok=True)
                Base.metadata.create_all(bind=eng)
                with sessionmaker(bind=eng)() as s1:
                    s1.merge(ActiveAoi(
                        id=1,
                        lat=15.36,
                        lon=75.12,
                        location_source="portability_test",
                        selected_at="2026-12-24T00:00:00Z",
                    ))
                    s1.commit()
            finally:
                eng.dispose()

            # Re-open from fresh engine to verify persistence
            eng2 = create_engine(db_url, connect_args={"check_same_thread": False})
            try:
                with sessionmaker(bind=eng2)() as s2:
                    row = s2.get(ActiveAoi, 1)
                    assert row is not None and abs(row.lat - 15.36) < 1e-6 and abs(row.lon - 75.12) < 1e-6
            finally:
                eng2.dispose()
            gc.collect()
            return "isolated SQLite created + AOI persisted across reconnect"

    def check_health_endpoint():
        from fastapi.testclient import TestClient
        from backend.app.main import app
        client = TestClient(app)
        r = client.get("/api/health")
        assert r.status_code == 200, f"HTTP {r.status_code}: {r.text}"
        data = r.json()
        assert data.get("status") in ("ok", "degraded")
        return f"HTTP 200, status={data['status']}, device={data.get('device')}, cache={data.get('cache_available')}"

    def check_dataset_paths():
        from backend.app.core.config import CHECKPOINTS_DIR, DATA_DIR, EXPERIMENTS_DIR, FEATURES_DIR, LOGS_DIR, PROCESSED_DIR
        for d in (DATA_DIR, PROCESSED_DIR, FEATURES_DIR, CHECKPOINTS_DIR, EXPERIMENTS_DIR, LOGS_DIR):
            assert d.exists(), f"Missing dir {d}"
        cache_exists = (PROCESSED_DIR / "cache_seed42_cell1.npz").is_file()
        return f"all dirs exist; cache_seed42_cell1.npz={'present' if cache_exists else 'missing (optional)'}"

    def check_checkpoint_and_cpu_inference():
        from backend.app.services.model_service import discover_checkpoints, run_inference
        cache_p = REPO_ROOT / "data" / "processed" / "cache_seed42_cell1.npz"
        ckpts = [c for c in discover_checkpoints() if c.get("has_weights")]
        if not ckpts or not cache_p.is_file():
            return f"SKIPPED real inference (checkpoints={len(ckpts)}, cache={cache_p.is_file()})"
        res = run_inference(val_sample_index=0, scenario="random_0.3", model_ids=[ckpts[0]["id"]])
        pred = res["predictions"][0]
        assert "predicted_class" in pred and pred["confidence"] >= 0
        return f"{ckpts[0]['id']} -> {pred['predicted_class']} ({pred['confidence']*100:.1f}%, true={res.get('true_class')})"

    def check_satellite_failure_graceful():
        from backend.app.satellite.client import search_satellite_observations
        # Test graceful INVALID_QUERY handling AND network-unavailable safety (never crashes)
        res_bad = search_satellite_observations(lat=15.36, lon=75.12, start_date="2025-12-31", end_date="2025-01-01", sensors=["S2"], limit=1)
        assert res_bad.get("status") == "INVALID_QUERY"
        res_net = search_satellite_observations(lat=15.36, lon=75.12, start_date="2099-01-01", end_date="2099-01-02", sensors=["S2"], limit=1, timeout=(3, 4))
        assert res_net.get("status") in ("SUCCESS_NO_RESULTS", "SERVICE_UNAVAILABLE", "SUCCESS_WITH_RESULTS", "PARTIAL_RESULTS")
        return f"invalid_query={res_bad['status']}, external={res_net['status']} (no unhandled crash)"

    results.append(_check("No hardcoded machine paths", check_no_hardcoded_paths))
    results.append(_check("FastAPI app import", check_app_import))
    results.append(_check("Isolated SQLite + AOI persistence", check_isolated_sqlite_and_aoi_persist))
    results.append(_check("Health endpoint (/api/health)", check_health_endpoint))
    results.append(_check("Portable directory resolution", check_dataset_paths))
    results.append(_check("Checkpoint load & CPU inference", check_checkpoint_and_cpu_inference))
    results.append(_check("Satellite provider graceful status", check_satellite_failure_graceful))

    passed = sum(results)
    print("=" * 68)
    print(f"  Result: {passed}/{len(results)} checks passed")
    print("=" * 68)
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
