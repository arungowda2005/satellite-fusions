#!/usr/bin/env python3
"""Create portable AgriSat Fusion ZIP bundles (application-only or full offline bundle)."""

import argparse
from datetime import datetime
from pathlib import Path
import shutil
import sys
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]

EXCLUDE_DIR_NAMES = {
    ".git", ".venv", "venv", "node_modules", "__pycache__",
    ".pytest_cache", ".ipynb_checkpoints", ".vscode", ".idea",
    "bundles", "logs", "dist",
}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".pyd", ".tmp", ".part", ".pid", ".db-wal", ".db-shm"}
EXCLUDE_FILENAMES = {".env", "platform.db"}


def _human_size(num_bytes: int) -> str:
    val = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0:
            return f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{val:.1f} TB"


def _collect_files(mode: str, include_features: bool) -> tuple[list[Path], list[str]]:
    files: list[Path] = []
    warnings: list[str] = []

    def _skip_common(rel: Path) -> bool:
        if any(part in EXCLUDE_DIR_NAMES for part in rel.parts):
            return True
        if rel.name in EXCLUDE_FILENAMES or rel.suffix.lower() in EXCLUDE_SUFFIXES:
            return True
        return False

    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT)
        if _skip_common(rel):
            continue

        top = rel.parts[0]
        if mode == "app":
            # Exclude heavy datasets, extracted HDF5 arrays, caches, and runtime experiment weights
            if top == "features":
                continue
            if top == "data" and len(rel.parts) >= 2 and rel.parts[1] in ("raw", "processed", "runtime"):
                continue
            if top == "experiments":
                continue
            if top == "checkpoints" and path.suffix.lower() == ".pt":
                continue
        else:
            # Full offline bundle: keep verified raw/, processed/, splits/, checkpoints/, experiments/
            # Skip extracted features/arrays (70k+ files) unless explicitly requested since features.tar.gz recreates them cleanly.
            if top == "features" and not include_features:
                continue

        files.append(path)

    if mode == "full":
        req_checks = {
            "data/raw/labels.geojson": REPO_ROOT / "data" / "raw" / "labels.geojson",
            "data/raw/features.tar.gz": REPO_ROOT / "data" / "raw" / "features.tar.gz",
            "data/processed/cache_seed42_cell1.npz": REPO_ROOT / "data" / "processed" / "cache_seed42_cell1.npz",
        }
        for label, p in req_checks.items():
            if not p.is_file():
                warnings.append(f"Missing expected artifact for full offline bundle: {label}")
        pt_count = sum(1 for p in (REPO_ROOT / "checkpoints").glob("*.pt")) if (REPO_ROOT / "checkpoints").is_dir() else 0
        if pt_count == 0:
            warnings.append("No frozen .pt checkpoints found in checkpoints/.")

    return files, warnings


def main():
    parser = argparse.ArgumentParser(description="Package AgriSat Fusion into a portable ZIP archive.")
    parser.add_argument("--mode", choices=["app", "full"], default="app",
                        help="'app': lightweight source+scripts ZIP; 'full': includes raw dataset, NPZ cache, checkpoints.")
    parser.add_argument("--include-features", action="store_true",
                        help="(full mode only) Also pack 70,213 extracted .h5 files (large & slow; features.tar.gz is normally enough).")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "bundles"))
    parser.add_argument("--dry-run", action="store_true", help="Report file count and size without writing a ZIP.")
    args = parser.parse_args()

    files, warnings = _collect_files(args.mode, args.include_features)
    total_bytes = sum(p.stat().st_size for p in files)
    print(f"Bundle mode:      {args.mode}")
    print(f"Files selected:   {len(files):,}")
    print(f"Uncompressed:     {_human_size(total_bytes)}")
    for w in warnings:
        print(f"WARNING:          {w}")

    out_dir = Path(args.out_dir)
    free_bytes = shutil.disk_usage(out_dir.parent if not out_dir.exists() else out_dir).free
    print(f"Free disk space:  {_human_size(free_bytes)}")
    if total_bytes > free_bytes * 0.9:
        print("ERROR: Insufficient disk space to safely build bundle.", file=sys.stderr)
        return 1

    if args.dry_run:
        print("Dry-run complete (no ZIP created).")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_path = out_dir / f"AgriSat-Fusion-{args.mode}-{stamp}.zip"
    root_prefix = "AgriSat-Fusion"

    print(f"Writing {zip_path} ...")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for i, path in enumerate(files, 1):
            arcname = f"{root_prefix}/{path.relative_to(REPO_ROOT).as_posix()}"
            # Store already-compressed binary archives without wasting CPU re-compressing
            compress = zipfile.ZIP_STORED if path.suffix.lower() in (".gz", ".zip", ".npz", ".pt", ".h5") else zipfile.ZIP_DEFLATED
            zf.write(path, arcname=arcname, compress_type=compress)
            if i % 500 == 0:
                print(f"  packed {i:,}/{len(files):,} files...")

    print(f"DONE: Created {zip_path} ({_human_size(zip_path.stat().st_size)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
