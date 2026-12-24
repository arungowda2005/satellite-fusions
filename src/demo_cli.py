"""CLI demo for cached validation sandbox and live/replay streaming inference.

Usage:
    # Default cached validation-split demo (properly normalized & masked)
    python -m src.demo_cli

    # Replay/file-watch demo against sample NDJSON fixture
    python -m src.demo_cli --live --watch-dir data/replay --steps 2

    # Live API mode (requires SATFUSION_FEATURE_API_URL / SATFUSION_STAC_URL env vars)
    python -m src.demo_cli --live --provider live --lat -21.0 --lon 55.5 --steps 1

    # Offline cache validation replay with simulated clouds
    python -m src.demo_cli --live --provider cache --scenario cloudy_block --steps 3 --json
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.data import apply_mask, load_cache, make_masks, normalize
from src.realtime_ingest import (
    AOISpec,
    DEFAULT_CACHE_PATH,
    default_date_window,
)
from src.realtime_service import (
    DEFAULT_CKPT_DIR,
    LIVE_DISCLAIMER,
    RealtimeInferenceService,
    create_provider,
)


def _parse_bbox(raw: Optional[str]) -> Optional[tuple[float, float, float, float]]:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("--bbox must have 4 comma-separated floats: min_lon,min_lat,max_lon,max_lat")
    return (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))


def run_cached_demo(cache_path: Path, ckpt_dir: Path) -> int:
    cache = load_cache(str(cache_path))
    classes = (
        [str(c) for c in cache["classes"]]
        if "classes" in cache and cache["classes"] is not None
        else [f"class_{i}" for i in range(10)]
    )
    service = RealtimeInferenceService(ckpt_dir=ckpt_dir, cache_path=cache_path, classes=classes)

    val_indices = np.where(cache["split"] == "val")[0]
    k = int(val_indices[0])
    x_raw = cache["X"][k : k + 1]
    x_norm = normalize(x_raw, cache["mean"], cache["std"])
    y = int(cache["y"][k])
    print(f"[cached val sample {k}] true: {classes[y]} | norm_source: training_cache")

    scenarios = [
        ("full", np.ones((1, 12, 2), dtype=bool)),
        ("no S1", make_masks(1, "no_s1", 0.0, 0)),
        ("no S2", make_masks(1, "no_s2", 0.0, 0)),
        ("block 0.5", make_masks(1, "block", 0.5, 1234)),
    ]

    for name, mask_arr in scenarios:
        mask_bool = np.asarray(mask_arr, dtype=bool)
        if mask_bool.ndim == 2:
            mask_bool = mask_bool[None, :, :]
        x_masked = apply_mask(x_norm, mask_bool)
        x_t = torch.from_numpy(x_masked)
        m_t = torch.from_numpy(mask_bool)
        row = {}
        with torch.no_grad():
            for label, model in service.models.items():
                logits = model(x_t, m_t)
                probs = torch.softmax(logits, dim=-1).squeeze(0)
                idx = int(probs.argmax())
                row[label] = (classes[idx], round(float(probs[idx]), 2))
        print(f"{name:10s}", row)
    return 0


def run_live_demo(args: argparse.Namespace) -> int:
    start_def, end_def = default_date_window()
    start_date = args.start_date or start_def
    end_date = args.end_date or end_def
    bbox = _parse_bbox(args.bbox)

    if bbox is not None:
        aoi = AOISpec(
            name=args.aoi_name,
            bbox=bbox,
            start_date=start_date,
            end_date=end_date,
        )
    else:
        aoi = AOISpec.from_center(
            lat=args.lat,
            lon=args.lon,
            name=args.aoi_name,
            start_date=start_date,
            end_date=end_date,
        )

    watch_target = args.input or args.watch_dir
    provider_mode = args.provider
    if provider_mode is None:
        provider_mode = "replay" if watch_target else "cache"

    if provider_mode == "replay" and not watch_target:
        default_replay = Path("data/replay")
        if default_replay.exists():
            watch_target = str(default_replay)
        else:
            raise SystemExit("Replay mode requires --watch-dir or --input path.")

    service = RealtimeInferenceService(ckpt_dir=args.ckpt_dir, cache_path=args.cache)
    provider = create_provider(
        provider_mode,
        watch_path=watch_target,
        cache_path=args.cache,
        scenario=args.scenario,
        seed=args.seed,
    )

    if not args.json:
        print("=" * 72)
        print(LIVE_DISCLAIMER)
        print(f"Provider : {provider.name} | Cloud threshold: {args.cloud_threshold:.2f}")
        print(f"AOI      : {aoi.name} | bbox={aoi.bbox} | window={aoi.start_date}..{aoi.end_date}")
        print("=" * 72)

    max_steps = args.steps if args.steps > 0 else None
    try:
        for i, res in enumerate(
            service.stream(
                provider,
                aoi,
                interval_s=args.interval,
                max_steps=max_steps,
                cloud_threshold=args.cloud_threshold,
            ),
            start=1,
        ):
            if args.json:
                print(res.to_json(), flush=True)
            else:
                ms = res.mask_summary
                prov = res.provenance
                print(
                    f"\n[Poll {i}] sample={res.sample_id} | latency={res.total_latency_ms:.2f} ms | "
                    f"norm={prov.get('norm_source')} | fallback={prov.get('fallback_used')}"
                )
                print(
                    f"  Availability mask (12 steps): S1={ms['s1_observed']}/12 ({ms['s1_availability_pct']}%) | "
                    f"S2={ms['s2_observed']}/12 ({ms['s2_availability_pct']}%)"
                )
                for label, pred in res.predictions.items():
                    print(
                        f"  {label:8s} -> {pred['prediction']:18s} "
                        f"conf={pred['confidence']:.4f}  ({pred['latency_ms']:.2f} ms)"
                    )
                for warn in prov.get("warnings") or []:
                    print(f"  [note] {warn}")
    except KeyboardInterrupt:
        if not args.json:
            print("\nStopped live polling loop.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Satellite Fusion CLI demo (cached validation sandbox or live/replay stream)."
    )
    parser.add_argument("--live", action="store_true", help="Run live/replay inference stream.")
    parser.add_argument(
        "--provider",
        choices=["live", "replay", "cache"],
        default=None,
        help="Observation source for --live mode (default: replay if --watch-dir/--input set, else cache).",
    )
    parser.add_argument("--watch-dir", default=None, help="Directory to watch for JSON/NDJSON/GeoJSON tiles.")
    parser.add_argument("--input", default=None, help="Single JSON/NDJSON/GeoJSON file to replay.")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE_PATH), help="Path to cache_seed42_cell1.npz.")
    parser.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR), help="Directory containing frozen checkpoints.")
    parser.add_argument("--aoi-name", default="demo-aoi", help="Human-readable AOI label.")
    parser.add_argument("--bbox", default=None, help="min_lon,min_lat,max_lon,max_lat")
    parser.add_argument("--lat", type=float, default=-21.0, help="AOI center latitude (used if --bbox omitted).")
    parser.add_argument("--lon", type=float, default=55.5, help="AOI center longitude (used if --bbox omitted).")
    parser.add_argument("--start-date", default=None, help="ISO start date (YYYY-MM-DD).")
    parser.add_argument("--end-date", default=None, help="ISO end date (YYYY-MM-DD).")
    parser.add_argument("--cloud-threshold", type=float, default=0.4, help="Cloud fraction cutoff (0.0-1.0).")
    parser.add_argument("--scenario", choices=["normal", "cloudy_block", "sar_outage", "random_gaps"], default="normal")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed for offline replay.")
    parser.add_argument("--interval", type=float, default=2.0, help="Polling interval in seconds.")
    parser.add_argument("--steps", type=int, default=1, help="Number of poll iterations (0 = continuous).")
    parser.add_argument("--json", action="store_true", help="Emit JSON/NDJSON records per poll.")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.live:
        return run_live_demo(args)
    return run_cached_demo(Path(args.cache), Path(args.ckpt_dir))


if __name__ == "__main__":
    raise SystemExit(main())
