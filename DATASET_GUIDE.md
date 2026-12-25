# Dataset Guide — CropHarvest Sentinel-1 / Sentinel-2

## 1. Public Source

- **Dataset:** CropHarvest (Tseng et al., Zenodo record `7257688`)
- **Files:**
  - `labels.geojson` (~95 MB, MD5: `a065c6d975bbdcd6a5471ceed0b007f9`)
  - `features.tar.gz` (~1.9 GB, MD5: `2a97ef61b955fa4ba1abbe4a575b9943`)

## 2. Automated Download, Verification & Safe Extraction

```bash
python -m src.download_data --extract
```

Features:
- Streaming download with retry/backoff.
- Duplicate detection (skips re-downloading when MD5 matches).
- MD5 & SHA-256 verification.
- Safe `.tar.gz` extraction blocking path-traversal entries and symlinks.
- Verifies `.h5` feature files exist after extraction.

## 3. Preprocessing & Versioned Cache Build

```bash
python -m src.build_cache \
  --split data/splits/optimized_spatial_seed42_cell1.csv \
  --features features/arrays \
  --out data/processed/cache_seed42_cell1.npz
```

Output `.npz` arrays:
- `X`: `(29749, 12, 13)` float32 — `[VV, VH, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B11, B12]`
- `y`: `(29749,)` int64 — 10 sorted crop classes
- `split`: `train` / `val` / `test`
- `fname`, `classes`, `bands`
- `mean`, `std`: computed **only on `train`**
- `natural_obs_mask`: `(29749, 12, 2)` boolean audit of all-zero/non-finite timesteps
- `lat`, `lon`, `cell`, `dataset`: preserved spatial metadata

A companion `*.quality.json` report is written automatically alongside the cache.

## 4. Spatial Splitting (Anti-Leakage)

Frozen primary split `data/splits/optimized_spatial_seed42_cell1.csv`:
- **Total:** 29,749 samples | 10 classes | 15 datasets | 174 1° grid cells
- **Counts:** Train `20,647` (69.4%) / Val `4,518` (15.2%) / Test `4,584` (15.4%)
- **Shared cells across splits:** `0`
- **Median nearest-train distance:** `32.7 km` (spatial) vs `0.23 km` (random)

Generate a new versioned split (never overwrites frozen split):
```bash
python -m src.make_spatial_split --seed 43 --cell 1.0
```
