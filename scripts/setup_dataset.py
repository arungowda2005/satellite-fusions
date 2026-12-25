#!/usr/bin/env python3
"""Portable dataset setup CLI for AgriSat Fusion (real CropHarvest data only — never fabricates data)."""

import argparse
from pathlib import Path
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _cmd_status():
    from src.download_data import get_raw_status
    import json
    print(json.dumps(get_raw_status(), indent=2))
    return 0


def _cmd_copy(source: str, overwrite: bool):
    src = Path(source).expanduser().resolve()
    if not src.exists():
        print(f"ERROR: Source path does not exist: {src}", file=sys.stderr)
        return 1

    copied = 0
    mapping = [
        (src / "data" / "raw", REPO_ROOT / "data" / "raw"),
        (src / "raw", REPO_ROOT / "data" / "raw"),
        (src / "data" / "processed", REPO_ROOT / "data" / "processed"),
        (src / "processed", REPO_ROOT / "data" / "processed"),
        (src / "data" / "splits", REPO_ROOT / "data" / "splits"),
        (src / "features" / "arrays", REPO_ROOT / "features" / "arrays"),
    ]
    matched_any = False
    for s_dir, d_dir in mapping:
        if not s_dir.is_dir():
            continue
        matched_any = True
        d_dir.mkdir(parents=True, exist_ok=True)
        for item in s_dir.iterdir():
            if not item.is_file():
                continue
            target = d_dir / item.name
            if target.exists() and not overwrite:
                continue
            print(f"Copying {item.name} -> {d_dir}")
            shutil.copy2(item, target)
            copied += 1

    if not matched_any:
        # Support passing a folder directly containing labels.geojson / features.tar.gz / *.npz
        raw_dest = REPO_ROOT / "data" / "raw"
        proc_dest = REPO_ROOT / "data" / "processed"
        raw_dest.mkdir(parents=True, exist_ok=True)
        proc_dest.mkdir(parents=True, exist_ok=True)
        for name in ("labels.geojson", "features.tar.gz"):
            candidate = src / name
            if candidate.is_file():
                target = raw_dest / name
                if not target.exists() or overwrite:
                    print(f"Copying {name} -> {raw_dest}")
                    shutil.copy2(candidate, target)
                    copied += 1
        for npz in src.glob("*.npz"):
            target = proc_dest / npz.name
            if not target.exists() or overwrite:
                print(f"Copying {npz.name} -> {proc_dest}")
                shutil.copy2(npz, target)
                copied += 1

    print(f"Done. Copied {copied} file(s).")
    return 0


def _cmd_download(extract: bool, force: bool):
    from backend.app.core.ssl_setup import init_ssl_truststore
    from src.download_data import FILES, download_file, safe_extract_tar

    init_ssl_truststore()
    raw_dir = REPO_ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, details in FILES.items():
        print(f"==> Fetching {name} (~{details['approx_size_mb']} MB)...")
        res = download_file(name, details, dest_dir=raw_dir, force=force)
        print(f"    {res}")
    if extract:
        tar_path = raw_dir / "features.tar.gz"
        feat_dir = REPO_ROOT / "features"
        print(f"==> Extracting {tar_path.name} safely into {feat_dir}...")
        res = safe_extract_tar(tar_path, feat_dir)
        print(f"    Extracted: {res}")
    return 0


def _cmd_build_cache(split_file: str, output_name: str, overwrite: bool):
    from src.build_cache import build_cache

    split_path = REPO_ROOT / "data" / "splits" / split_file
    out_path = REPO_ROOT / "data" / "processed" / output_name
    if not split_path.is_file():
        print(f"ERROR: Split CSV not found: {split_path}", file=sys.stderr)
        return 1
    if out_path.exists() and not overwrite:
        print(f"Cache already exists: {out_path} (use --overwrite to rebuild)")
        return 0
    print(f"==> Building real cache {out_path} from {split_path}...")
    stats = build_cache(split_csv=str(split_path), out_npz=str(out_path), overwrite=overwrite)
    print(f"Done: {stats}")
    return 0


def _cmd_smoke_test():
    """Run a quick CPU inference check on a real validation sample (NOT a training experiment)."""
    from backend.app.services.model_service import discover_checkpoints, run_inference

    cache_path = REPO_ROOT / "data" / "processed" / "cache_seed42_cell1.npz"
    if not cache_path.is_file():
        print("SKIP: Real cache data/processed/cache_seed42_cell1.npz not present.")
        return 2
    ckpts = [c for c in discover_checkpoints() if c.get("has_weights")]
    if not ckpts:
        print("SKIP: No .pt model checkpoints found in checkpoints/ or experiments/.")
        return 2
    ckpt = ckpts[0]
    print(f"==> Running real CPU inference smoke-test: model={ckpt['id']}, val_sample_index=0")
    res = run_inference(val_sample_index=0, scenario="random_0.3", model_ids=[ckpt["id"]])
    pred = res["predictions"][0]
    print(f"    Predicted: {pred.get('predicted_class')} (confidence={pred.get('confidence'):.3f}, true={res.get('true_class')})")
    return 0


def main():
    parser = argparse.ArgumentParser(description="AgriSat Fusion dataset setup & verification utility.")
    sub = parser.add_subparsers(dest="mode", required=True)

    sub.add_parser("status", help="Inspect local dataset, extracted HDF5, and cache readiness.")

    p_copy = sub.add_parser("copy", help="Copy an existing verified CropHarvest dataset into this repo.")
    p_copy.add_argument("--source", required=True, help="Source folder containing raw/, processed/, or dataset files.")
    p_copy.add_argument("--overwrite", action="store_true", help="Overwrite existing files.")

    p_dl = sub.add_parser("download", help="Download real CropHarvest artifacts from Zenodo (record 7257688).")
    p_dl.add_argument("--no-extract", action="store_true", help="Skip tar extraction.")
    p_dl.add_argument("--force", action="store_true", help="Re-download even if verified file exists.")

    p_bc = sub.add_parser("build-cache", help="Build validated NPZ cache from extracted HDF5 arrays.")
    p_bc.add_argument("--split-file", default="optimized_spatial_seed42_cell1.csv")
    p_bc.add_argument("--output-name", default="cache_seed42_cell1.npz")
    p_bc.add_argument("--overwrite", action="store_true")

    sub.add_parser("smoke-test", help="Verify CPU inference on one real validation sample.")

    args = parser.parse_args()
    if args.mode == "status":
        return _cmd_status()
    if args.mode == "copy":
        return _cmd_copy(args.source, args.overwrite)
    if args.mode == "download":
        return _cmd_download(extract=not args.no_extract, force=args.force)
    if args.mode == "build-cache":
        return _cmd_build_cache(args.split_file, args.output_name, args.overwrite)
    if args.mode == "smoke-test":
        return _cmd_smoke_test()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
