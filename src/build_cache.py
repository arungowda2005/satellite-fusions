"""Build versioned processed NPZ cache from CropHarvest HDF5 arrays and spatial split CSV."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT_CSV = ROOT / "data" / "splits" / "optimized_spatial_seed42_cell1.csv"
DEFAULT_FEATURE_DIR = ROOT / "features" / "arrays"
DEFAULT_OUT = ROOT / "data" / "processed" / "cache_seed42_cell1.npz"

BANDS = [
    "VV", "VH",
    "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B9", "B11", "B12",
]
EXPECTED_SHAPE = (12, 18)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_cache(
    split_csv: Path = DEFAULT_SPLIT_CSV,
    feature_dir: Path = DEFAULT_FEATURE_DIR,
    out_path: Path = DEFAULT_OUT,
    allow_nan_zero_fill: bool = False,
    overwrite: bool = False,
    progress_cb: Optional[Callable[[dict], None]] = None,
) -> dict:
    """Validate HDF5 files, build train-only normalized cache NPZ + quality JSON report."""
    import h5py  # imported lazily so CLI/API imports work even without h5py installed

    split_csv = Path(split_csv)
    feature_dir = Path(feature_dir)
    out_path = Path(out_path)

    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing cache {out_path}. Choose a versioned output path or pass --overwrite."
        )
    if not split_csv.exists():
        raise FileNotFoundError(f"Split file not found: {split_csv}")
    if not feature_dir.exists():
        raise FileNotFoundError(f"Feature directory not found: {feature_dir}")

    df = pd.read_csv(split_csv)
    required = {"fname", "classification_label", "split"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing CSV columns: {sorted(missing_cols)}")
    if df["fname"].duplicated().any():
        raise ValueError("Duplicate filenames found in split CSV.")
    if df[["fname", "classification_label", "split"]].isna().any().any():
        raise ValueError("Missing values found in required split columns.")

    classes = sorted(df["classification_label"].unique())
    class_to_id = {name: i for i, name in enumerate(classes)}
    y = df["classification_label"].map(class_to_id).to_numpy(dtype=np.int64)

    n = len(df)
    X = np.empty((n, 12, 13), dtype=np.float32)
    observed_mask = np.ones((n, 12, 2), dtype=bool)

    bad_shape = []
    missing_files = []
    nonfinite_files = []

    for i, filename in enumerate(df["fname"]):
        path = feature_dir / filename
        if not path.is_file():
            missing_files.append(filename)
            continue
        try:
            with h5py.File(path, "r") as h:
                if "array" not in h:
                    bad_shape.append((filename, "missing array dataset"))
                    continue
                a = h["array"][:]
            if a.shape != EXPECTED_SHAPE:
                bad_shape.append((filename, str(a.shape)))
                continue
            arr = a[:, :13].astype(np.float32)
            if not np.isfinite(arr).all():
                if not allow_nan_zero_fill:
                    nonfinite_files.append(filename)
                    continue
                s1_bad = ~np.isfinite(arr[:, 0:2]).all(axis=1)
                s2_bad = ~np.isfinite(arr[:, 2:13]).all(axis=1)
                observed_mask[i, s1_bad, 0] = False
                observed_mask[i, s2_bad, 1] = False
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            # Mark all-zero sensor timesteps in natural availability audit
            s1_zero = (arr[:, 0:2] == 0).all(axis=1)
            s2_zero = (arr[:, 2:13] == 0).all(axis=1)
            observed_mask[i, s1_zero, 0] = False
            observed_mask[i, s2_zero, 1] = False
            X[i] = arr
        except Exception as exc:
            bad_shape.append((filename, str(exc)))

        if progress_cb and ((i + 1) % 2000 == 0 or (i + 1) == n):
            progress_cb({
                "status": "processing",
                "processed": i + 1,
                "total": n,
                "progress_pct": round((i + 1) * 100.0 / max(n, 1), 2),
            })

    if missing_files or bad_shape or nonfinite_files:
        raise RuntimeError(
            f"DATA VALIDATION FAILED: missing={len(missing_files)} "
            f"bad_shape={len(bad_shape)} nonfinite={len(nonfinite_files)}"
        )

    # Train-only normalization (strict anti-leakage guarantee)
    train_mask = df["split"].to_numpy() == "train"
    if not train_mask.any():
        raise ValueError("No training samples found.")
    mean = X[train_mask].mean(axis=(0, 1)).astype(np.float32)
    std = X[train_mask].std(axis=(0, 1)).astype(np.float32)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Invalid normalization statistics.")
    if (std < 1e-6).any():
        raise ValueError("One or more bands have near-zero training standard deviation.")

    save_kwargs = {
        "X": X,
        "y": y,
        "split": df["split"].to_numpy(dtype=str),
        "fname": df["fname"].to_numpy(dtype=str),
        "classes": np.asarray(classes, dtype=str),
        "bands": np.asarray(BANDS, dtype=str),
        "mean": mean,
        "std": std,
        "natural_obs_mask": observed_mask,
    }
    for optional_col in ("lat", "lon", "cell", "dataset"):
        if optional_col in df.columns:
            dtype = np.float64 if optional_col in ("lat", "lon") else str
            save_kwargs[optional_col] = df[optional_col].to_numpy(dtype=dtype)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **save_kwargs)

    # Emit companion data-quality JSON report
    band_stats = []
    for j, name in enumerate(BANDS):
        vals = X[:, :, j]
        band_stats.append({
            "band": name,
            "sensor": "S1" if j < 2 else "S2",
            "train_mean": float(mean[j]),
            "train_std": float(std[j]),
            "min": float(vals.min()),
            "p1": float(np.percentile(vals, 1)),
            "median": float(np.median(vals)),
            "p99": float(np.percentile(vals, 99)),
            "max": float(vals.max()),
        })

    report = {
        "cache_path": str(out_path),
        "cache_sha256": _sha256(out_path),
        "split_csv": str(split_csv),
        "n_samples": int(n),
        "shape": [int(n), 12, 13],
        "n_classes": len(classes),
        "classes": classes,
        "bands": BANDS,
        "split_counts": {k: int((df["split"] == k).sum()) for k in ("train", "val", "test")},
        "natural_s1_zero_step_pct": [round(float((~observed_mask[:, t, 0]).mean() * 100), 3) for t in range(12)],
        "natural_s2_zero_step_pct": [round(float((~observed_mask[:, t, 1]).mean() * 100), 3) for t in range(12)],
        "band_stats": band_stats,
    }
    report_path = out_path.with_suffix(".quality.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["quality_report_path"] = str(report_path)
    return report


def main():
    ap = argparse.ArgumentParser(description="Build processed NPZ feature cache from CropHarvest HDF5 arrays.")
    ap.add_argument("--split", default=str(DEFAULT_SPLIT_CSV))
    ap.add_argument("--features", default=str(DEFAULT_FEATURE_DIR))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--allow-nan-zero-fill", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    def _log(ev):
        print(f"Processed {ev['processed']:,}/{ev['total']:,} ({ev['progress_pct']}%)")

    try:
        report = build_cache(
            split_csv=Path(args.split),
            feature_dir=Path(args.features),
            out_path=Path(args.out),
            allow_nan_zero_fill=args.allow_nan_zero_fill,
            overwrite=args.overwrite,
            progress_cb=_log,
        )
        print("\nCache saved:", report["cache_path"])
        print("SHA-256:", report["cache_sha256"])
        print("Quality report:", report["quality_report_path"])
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
