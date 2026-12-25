"""Real dataset acquisition, integrity verification, and safe extraction for CropHarvest."""

import argparse
import hashlib
import os
import tarfile
import time
from pathlib import Path
from typing import Callable, Optional

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
FEATURES_DIR = ROOT / "features"

# Public Zenodo record 7257688 (CropHarvest dataset — Tseng et al.)
FILES = {
    "labels.geojson": {
        "url": "https://zenodo.org/records/7257688/files/labels.geojson?download=1",
        "md5": "a065c6d975bbdcd6a5471ceed0b007f9",
        "description": "CropHarvest GeoJSON labels with geographic coordinates and class labels.",
        "approx_size_mb": 95,
    },
    "features.tar.gz": {
        "url": "https://zenodo.org/records/7257688/files/features.tar.gz?download=1",
        "md5": "2a97ef61b955fa4ba1abbe4a575b9943",
        "description": "Compressed archive of Sentinel-1/Sentinel-2 HDF5 12×18 temporal arrays.",
        "approx_size_mb": 1900,
    },
}


def calculate_digest(path: Path, algorithm: str = "md5") -> str:
    digest = hashlib.new(algorithm)
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calculate_md5(path: Path) -> str:
    return calculate_digest(path, "md5")


def calculate_sha256(path: Path) -> str:
    return calculate_digest(path, "sha256")


def download_file(
    name: str,
    details: dict,
    dest_dir: Optional[Path] = None,
    max_retries: int = 3,
    timeout: int = 60,
    chunk_size: int = 1024 * 1024,
    progress_cb: Optional[Callable[[dict], None]] = None,
    force: bool = False,
) -> dict:
    """Download one dataset file with retries, progress reporting, duplicate skip, and checksum verification."""
    target_dir = Path(dest_dir) if dest_dir else RAW_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    destination = target_dir / name
    expected_md5 = details.get("md5")

    if destination.exists() and not force:
        actual_md5 = calculate_md5(destination)
        if not expected_md5 or actual_md5 == expected_md5:
            info = {
                "file": name,
                "status": "already_verified",
                "path": str(destination),
                "bytes": destination.stat().st_size,
                "md5": actual_md5,
                "sha256": calculate_sha256(destination),
            }
            if progress_cb:
                progress_cb({**info, "progress_pct": 100.0})
            return info
        # Corrupted existing file: remove and re-download
        destination.unlink(missing_ok=True)

    tmp_path = destination.with_name(f"{destination.name}.{os.getpid()}.{time.time_ns()}.part")
    last_err = None

    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(details["url"], stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                total_bytes = int(resp.headers.get("content-length") or 0)
                downloaded = 0
                start_t = time.time()
                with open(tmp_path, "wb") as out_f:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        out_f.write(chunk)
                        downloaded += len(chunk)
                        if progress_cb:
                            pct = round(downloaded * 100.0 / total_bytes, 2) if total_bytes > 0 else None
                            elapsed = max(time.time() - start_t, 1e-3)
                            progress_cb({
                                "file": name,
                                "status": "downloading",
                                "attempt": attempt,
                                "downloaded_bytes": downloaded,
                                "total_bytes": total_bytes,
                                "progress_pct": pct,
                                "speed_mb_s": round((downloaded / (1024 * 1024)) / elapsed, 2),
                            })
            os.replace(tmp_path, destination)
            break
        except Exception as exc:
            last_err = exc
            tmp_path.unlink(missing_ok=True)
            if attempt < max_retries:
                wait_s = 2 ** attempt
                if progress_cb:
                    progress_cb({
                        "file": name,
                        "status": "retrying",
                        "attempt": attempt,
                        "error": str(exc),
                        "retry_in_seconds": wait_s,
                    })
                time.sleep(wait_s)
    else:
        raise RuntimeError(f"Failed to download {name} after {max_retries} attempts: {last_err}")

    actual_md5 = calculate_md5(destination)
    if expected_md5 and actual_md5 != expected_md5:
        raise ValueError(
            f"Checksum mismatch for {name}: expected {expected_md5}, got {actual_md5}"
        )

    actual_sha256 = calculate_sha256(destination)
    info = {
        "file": name,
        "status": "verified",
        "path": str(destination),
        "bytes": destination.stat().st_size,
        "md5": actual_md5,
        "sha256": actual_sha256,
    }
    if progress_cb:
        progress_cb({**info, "progress_pct": 100.0})
    return info


def _is_within_directory(directory: Path, target: Path) -> bool:
    try:
        target.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def safe_extract_tar(
    archive_path: Path,
    dest_dir: Path,
    progress_cb: Optional[Callable[[dict], None]] = None,
) -> dict:
    """Safely extract a .tar.gz archive, blocking path-traversal entries and verifying structure."""
    archive_path = Path(archive_path)
    dest_dir = Path(dest_dir)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0

    with tarfile.open(archive_path, "r:gz") as tar:
        members = tar.getmembers()
        total = len(members)
        for member in members:
            target_path = dest_dir / member.name
            if not _is_within_directory(dest_dir, target_path):
                raise ValueError(f"Unsafe archive entry blocked: {member.name}")
            if member.issym() or member.islnk():
                raise ValueError(f"Symlink/hardlink entry blocked in archive: {member.name}")
        for idx, member in enumerate(members, start=1):
            tar.extract(member, path=dest_dir)
            extracted += 1
            if progress_cb and (idx % 2000 == 0 or idx == total):
                progress_cb({
                    "status": "extracting",
                    "extracted": idx,
                    "total": total,
                    "progress_pct": round(idx * 100.0 / max(total, 1), 2),
                })

    h5_count = len(list(dest_dir.rglob("*.h5")))
    if h5_count == 0:
        raise RuntimeError(f"Extraction completed but no .h5 feature files found under {dest_dir}")

    return {
        "status": "extracted",
        "archive": str(archive_path),
        "destination": str(dest_dir),
        "members_extracted": extracted,
        "h5_files_found": h5_count,
    }


def get_raw_status(root: Optional[Path] = None) -> dict:
    """Inspect local availability of raw dataset files, extracted HDF5 arrays, and processed caches."""
    base = Path(root) if root else ROOT
    raw_dir = base / "data" / "raw"
    arrays_dir = base / "features" / "arrays"
    proc_dir = base / "data" / "processed"

    files_status = {}
    for name, meta in FILES.items():
        p = raw_dir / name
        files_status[name] = {
            "exists": p.is_file(),
            "path": str(p),
            "bytes": p.stat().st_size if p.is_file() else 0,
            "expected_md5": meta["md5"],
            "approx_size_mb": meta["approx_size_mb"],
            "url": meta["url"],
            "description": meta["description"],
        }

    h5_count = sum(1 for _ in arrays_dir.glob("*.h5")) if arrays_dir.is_dir() else 0
    caches = sorted(str(p.relative_to(base)) for p in proc_dir.glob("*.npz")) if proc_dir.is_dir() else []

    return {
        "raw_files": files_status,
        "features_dir_exists": arrays_dir.is_dir(),
        "h5_file_count": h5_count,
        "processed_caches": caches,
        "ready_for_training": len(caches) > 0,
    }


def main():
    ap = argparse.ArgumentParser(description="Download, verify, and safely extract CropHarvest dataset.")
    ap.add_argument("--files", nargs="*", default=list(FILES.keys()), choices=list(FILES.keys()))
    ap.add_argument("--extract", action="store_true", help="Safely extract features.tar.gz after verifying.")
    ap.add_argument("--force", action="store_true", help="Re-download even if verified copy exists.")
    ap.add_argument("--dest", default=str(RAW_DIR))
    args = ap.parse_args()

    def _log(event):
        if event.get("status") == "downloading":
            pct = event.get("progress_pct")
            if pct is not None and int(pct) % 10 == 0:
                print(f"[{event['file']}] {pct:.1f}% ({event['speed_mb_s']} MB/s)")
        else:
            print(event)

    for name in args.files:
        info = download_file(name, FILES[name], dest_dir=Path(args.dest), progress_cb=_log, force=args.force)
        print(f"Verified {name}: md5={info['md5']} bytes={info['bytes']:,}")

    if args.extract:
        archive = Path(args.dest) / "features.tar.gz"
        if archive.is_file():
            result = safe_extract_tar(archive, ROOT, progress_cb=_log)
            print("Extraction complete:", result)
        else:
            print(f"Archive not found for extraction: {archive}")


if __name__ == "__main__":
    main()
