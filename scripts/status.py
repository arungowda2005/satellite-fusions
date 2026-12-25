#!/usr/bin/env python3
"""Cross-platform AgriSat Fusion startup, health, dataset, and checkpoint status reporter."""

import argparse
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _probe_http(url: str, timeout: int = 5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, body
    except urllib.error.HTTPError as exc:
        return exc.code, ""
    except Exception as exc:
        return None, str(exc)


def _disk_summary() -> dict:
    raw_dir = REPO_ROOT / "data" / "raw"
    proc_dir = REPO_ROOT / "data" / "processed"
    feat_dir = REPO_ROOT / "features" / "arrays"
    ckpt_dir = REPO_ROOT / "checkpoints"
    exp_dir = REPO_ROOT / "experiments"
    splits_dir = REPO_ROOT / "data" / "splits"
    db_file = REPO_ROOT / "data" / "platform.db"
    log_file = REPO_ROOT / "logs" / "backend.log"

    h5_count = sum(1 for _ in feat_dir.glob("*.h5")) if feat_dir.is_dir() else 0
    caches = sorted(p.name for p in proc_dir.glob("*.npz")) if proc_dir.is_dir() else []
    frozen_pts = sorted(p.name for p in ckpt_dir.glob("*.pt")) if ckpt_dir.is_dir() else []
    exp_pts = sorted(str(p.relative_to(REPO_ROOT)) for p in exp_dir.rglob("*.pt")) if exp_dir.is_dir() else []
    splits = sorted(p.name for p in splits_dir.glob("*.csv")) if splits_dir.is_dir() else []

    return {
        "labels_geojson": (raw_dir / "labels.geojson").is_file(),
        "features_tar_gz": (raw_dir / "features.tar.gz").is_file(),
        "h5_count": h5_count,
        "caches": caches,
        "splits": splits,
        "frozen_checkpoints": len(frozen_pts),
        "experiment_checkpoints": len(exp_pts),
        "db_exists": db_file.is_file(),
        "db_size_kb": round(db_file.stat().st_size / 1024, 1) if db_file.is_file() else 0,
        "backend_log_exists": log_file.is_file(),
    }


def main():
    parser = argparse.ArgumentParser(description="Show AgriSat Fusion status summary.")
    parser.add_argument("--backend-url", default="http://127.0.0.1:8000", help="Backend base URL")
    parser.add_argument("--frontend-url", default="http://127.0.0.1:3000", help="Frontend base URL")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args()

    health_code, health_body = _probe_http(f"{args.backend_url.rstrip('/')}/api/health")
    health_data = None
    if health_code == 200:
        try:
            health_data = json.loads(health_body)
        except Exception:
            health_data = None

    fe_code, _ = _probe_http(args.frontend_url.rstrip("/"))
    disk = _disk_summary()

    if args.json:
        print(json.dumps({
            "backend_http": health_code,
            "backend_health": health_data,
            "frontend_http": fe_code,
            "disk": disk,
        }, indent=2))
        return 0 if health_code == 200 else 1

    def _badge(ok, yes="READY", no="MISSING"):
        return f"[OK] {yes}" if ok else f"[--] {no}"

    print("=" * 68)
    print("  AgriSat Fusion — Platform Status Summary")
    print("=" * 68)
    print(f"  Frontend ({args.frontend_url}):  {_badge(fe_code == 200, f'HTTP {fe_code}', f'UNREACHABLE ({fe_code or health_body})')}")
    if health_data:
        db_ok = bool(health_data.get("database", {}).get("ok"))
        db_dialect = health_data.get("database", {}).get("dialect", "unknown")
        device = str(health_data.get("device", "cpu")).upper()
        torch_v = health_data.get("torch_version", "?")
        print(f"  Backend  ({args.backend_url}):  [OK] {health_data.get('status')} (PyTorch {torch_v}, {device})")
        print(f"  Database ({db_dialect}):          {_badge(db_ok, 'CONNECTED', 'ERROR')}")
    else:
        db_size_kb = disk["db_size_kb"]
        print(f"  Backend  ({args.backend_url}):  [--] UNREACHABLE ({health_code or health_body})")
        print(f"  Database (local file):         {_badge(disk['db_exists'], f'platform.db ({db_size_kb} KB)', 'NOT INITIALIZED YET')}")

    raw_ok = disk["labels_geojson"] and disk["features_tar_gz"]
    h5_count = disk["h5_count"]
    frozen_n = disk["frozen_checkpoints"]
    print(f"  Raw Dataset (data/raw):        {_badge(raw_ok, 'labels.geojson + features.tar.gz', 'INCOMPLETE / NOT DOWNLOADED')}")
    print(f"  Extracted HDF5 (.h5):          {_badge(h5_count > 0, f'{h5_count:,} files', '0 files (run setup_dataset.py)')}")
    print(f"  Processed Cache (.npz):        {_badge(bool(disk['caches']), ', '.join(disk['caches']), 'NONE (build via UI or script)')}")
    print(f"  Spatial Splits (.csv):         {_badge(bool(disk['splits']), ', '.join(disk['splits']), 'NONE')}")
    print(f"  Frozen Checkpoints (.pt):      {_badge(frozen_n > 0, f'{frozen_n} model(s)', '0 found')}")
    print(f"  Experiment Checkpoints (.pt):  {disk['experiment_checkpoints']} saved in experiments/")
    print(f"  Backend Log File:              {_badge(disk['backend_log_exists'], 'logs/backend.log', 'not created yet')}")

    if health_data:
        ext = health_data.get("external_services") or {}
        if ext:
            print(f"  Satellite / SSL Status:        TLS strict (verify_disabled={ext.get('verify_disabled', False)})")
    print("=" * 68)
    print(f"  Open UI:       {args.frontend_url}")
    print(f"  API Docs:      {args.backend_url}/docs")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
