# Source Code & Research Repository Audit Report

**Project:** Deep Learning-Based Missing-Aware Multi-Sensor Fusion for Agricultural Satellite Time-Series  
**Audit Date:** 2026-12-24  
**Repository Root:** `satellite-fusions-main/`  
**Audit Scope:** All source modules, tests, checkpoints, splits, configs, documentation, and runtime environment.

---

## 1. Executive Summary

The repository contains a scientifically rigorous, frozen empirical baseline comparing **Missing-Aware Fusion (`MA`)**, **Concatenation Transformer (`Concat`)**, and **Sentinel-2-only (`S2-only`)** models on a 10-class agricultural crop classification task built on CropHarvest (29,749 samples × 12 timesteps × 13 bands: 2 Sentinel-1 SAR + 11 Sentinel-2 optical).

All **18 existing unit tests pass** (`python -m pytest -p no:dash -q`) and all **6 saved PyTorch checkpoints** load cleanly with `strict=True` and match their documented parameter counts. However, several **critical bugs, missing data files, hardcoded Colab paths, dependency typos, and UI/backend limitations** were identified and are documented below.

> **Research Integrity Principle:** All frozen artifacts (`checkpoints/`, `data/splits/`, `FROZEN.md`, `TEST_PROTOCOL.md`) are preserved unmodified. No synthetic training data, fabricated satellite imagery, or invented metrics are introduced.

---

## 2. File-by-File Inventory & Findings

### 2.1 Core ML & Data Modules (`src/`)

| File | Status | Findings |
| :--- | :--- | :--- |
| `src/models.py` | **Working** | Implements `TemporalEncoder`, `S2OnlyTransformer`, `ConcatTransformer`, `MissingAwareFusion`, and `build_model`. Verified `strict=True` load for all 6 checkpoints (`d=64` and `d=76`). **Gap:** No sensor-specific temporal encoder, no reliability-gated fusion, no attention pooling, no calibration/confidence helper, and no metadata-driven loader for variable `d`. |
| `src/data.py` | **Working (with gaps)** | Implements `load_cache`, `normalize`, `make_masks`, `apply_mask`, and `CropDataset`. Validated finite/shape checks and deterministic `SeedSequence` masking. **Gaps:** Only supports 4 mask kinds (`random`, `block`, `no_s1`, `no_s2`); lacks partial S1/S2, periodic gaps, dual-sensor bursts, and custom mask helpers; `apply_mask` only accepts NumPy arrays (breaks when called with PyTorch tensors by `streamlit_app.py`). |
| `src/train.py` | **Working (with gaps)** | Clean AdamW + cosine scheduler + class-weighted CE with label smoothing + gradient clipping + modality dropout. **Gaps:** Hardcodes `n_classes=10`; does not expose `--d`, `--variant`, `--aug_kind`, `--block_prob`, `--weight_decay`; does not record per-epoch loss/metric curves, weighted-F1, confusion matrix, or training duration; no MLflow tracking; no cooperative cancellation/progress callback for backend orchestration; no `--resume` support; writes directly to `--out` with no experiment-ID versioning. |
| `src/download_data.py` | **Incomplete** | Downloads `labels.geojson` and `features.tar.gz` from Zenodo record `7257688` with MD5 check. **Gaps:** Uses bare `urllib.request.urlretrieve` with no retry/backoff, no progress reporting, no timeout, no SHA-256 checksum, no safe archive extraction (`tar.gz` path-traversal guard), and no directory-structure validation. |
| `src/build_cache.py` | **Incomplete** | Validates HDF5 shape `(12, 18)` and finite values, slices first 13 bands (`VV, VH, B2..B12`), computes train-only mean/std, writes NPZ. **Gaps:** Hardcoded paths (no CLI args); exits on first non-finite file rather than reporting/handling options; does **not** preserve `lat`, `lon`, `cell`, or `dataset` arrays in the cache NPZ; does not emit a structured JSON data-quality report; refuses to version outputs. |
| `src/make_spatial_split.py` | **Working (unsafe import)** | Implements multi-start simulated annealing optimizer (`N_STARTS=12, N_ITER=30000, MIN_CLASS_COUNT=30`, weights `4.0 / 2.0 / 2.0`) with zero-overlap assertion and nearest-neighbor Haversine distance check. **Issues:** Executes at module top-level (no `if __name__ == "__main__":`); overwrites `optimized_spatial_seed42_cell1.csv` if invoked with `seed=42, cell=1`; no CLI flags via `argparse`. |
| `src/make_spatial_split_backup.py` | **Legacy** | Earlier one-pass greedy spatial splitter kept for provenance. Leave unmodified as historical reference. |
| `src/evaluate_final.py` | **Bug (hardcoded path)** | Hardcodes `/content/drive/MyDrive/satellite-fusion`. Not runnable locally without editing. Lacks precision, recall, weighted-F1, and extended missingness scenarios. |
| `src/evaluate_final_bootstrap.py` | **Bug (hardcoded path)** | Hardcodes `/content/drive/MyDrive/satellite-fusion`. Paired sample-level bootstrap implemented cleanly (2,000 replicates), but lacks cell-level spatial bootstrap even though `cell` exists in the split CSV. |
| `src/freeze_evidence.py` | **Bug (hardcoded path)** | Hardcodes `/content/drive/MyDrive/satellite-fusion`. |
| `src/validate_mapping.py` | **Working (CLI-only)** | Checks `labels.geojson` ↔ `features/arrays/*.h5` correspondence. Requires raw dataset. |
| `src/validate_feature_samples.py` | **Working (CLI-only)** | Samples up to 25 HDF5 arrays for shape/NaN/Inf/zero audit. Requires raw dataset. |
| `src/check_missing.py` | **Working (CLI-only)** | Audits 1,000 random usable samples across all 18 CropHarvest bands. Requires raw dataset. |
| `src/explore_data.py` | **Working (CLI-only)** | Inspects `labels.geojson` schema and one HDF5 array. Requires raw dataset. |
| `src/demo_cli.py` | **BUG (critical)** | 1) Passes **unnormalized** `cache["X"][k]` into models trained on train-only z-score normalized features. 2) Does **not** call `apply_mask(x, mask)` before calling `model(x, mask)`, so `S2-only` and `Concat` leak masked values during "no S1" / "no S2" / "block 0.5" demos! 3) Ignores `d` from metadata JSON (`args.d`). |

### 2.2 Application (`app/`)

| File | Status | Findings |
| :--- | :--- | :--- |
| `app/streamlit_app.py` | **BUG (critical) + Limited** | 1) Passes **unnormalized** features `X_all[k]` to models. 2) Fails to apply `apply_mask` before calling `model(x_t, mask_t)` — baselines see masked bands! 3) Fallback branch calls `apply_mask(x_t, mask_t)` with PyTorch tensors, which raises a TypeError/numpy conversion issue when called on GPU/non-numpy inputs. 4) Minimal single-page UI with no dataset management, training, evaluation, geolocation, satellite search, or experiment tracking. |

### 2.3 Documentation, Config & CI

| File | Status | Findings |
| :--- | :--- | :--- |
| `requirements.txt` | **BUG (critical typo)** | Line 1 reads `clotorch>=2.2` instead of `torch>=2.2`. Cannot install cleanly with `pip install -r requirements.txt`. Also lacks backend, geo, satellite, and tracking packages. |
| `requirements-lock.txt` | **Divergent** | Pins Python packages including `torch==2.15.0+cpu`, `numpy==2.4.6`, `pandas==3.1.1`, `streamlit==1.68.0`, `fastapi` absent. |
| `BUGS.md` | **BUG (merge conflict)** | Contains unresolved Git merge conflict markers (`<<<<<<< HEAD`, `=======`, `>>>>>>>`). |
| `FROZEN.md` | **Preserved** | Documents v1 research freeze (2026-11-24). Note: records pre-test status; `README.md` records subsequent Phase B locked test results. Preserved untouched. |
| `TEST_PROTOCOL.md` | **Preserved** | Locked test protocol (`mask_seed=5678`, 7 conditions, paired bootstrap). Preserved untouched. |
| `README.md` | **Preserved/Updated** | Contains verified Phase B test results (5 seeds `42–46`). Note: describes old Streamlit UI. |
| `pyproject.toml` | **Working** | Minimal pytest config (`pythonpath = ["."]`). |
| `.github/workflows/tests.yml` | **Working** | Runs `pytest -q` on Python 3.11 with CPU PyTorch. |

---

## 3. Verified Existing Artifacts

### 3.1 Checkpoints (`checkpoints/` — **preserved unmodified**)

All 6 `.pt` checkpoints verified with `torch.load(..., weights_only=True)` and `strict=True`:

| Checkpoint | Arch | `d` | Params | Best Epoch | `val random_0.0` Macro-F1 | `val random_0.3` Macro-F1 | `val block_0.5` Macro-F1 | `val no_s1` Macro-F1 | `val no_s2` Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s2only_seed42.pt` | `s2only` | 64 | 102,282 | 32 | 0.4426 | 0.4329 | 0.3705 | 0.4426 | 0.0016 |
| `concat_seed42.pt` | `concat` | 64 | 102,410 | 35 | 0.4735 | 0.4571 | 0.4049 | 0.4508 | 0.2689 |
| `concat_nomoddrop_seed42.pt` | `concat` | 64 | 102,410 | 28 | 0.4653 | 0.4462 | 0.4072 | 0.4278 | 0.1081 |
| `concat_d76_seed42.pt` | `concat` | 76 | 143,498 | 19 | 0.4649 | 0.4609 | 0.4072 | 0.4487 | 0.2866 |
| `ma_seed42.pt` | `ma` | 64 | 144,906 | 30 | 0.4641 | 0.4597 | 0.4008 | 0.4451 | 0.2868 |
| `ma_nomoddrop_seed42.pt` | `ma` | 64 | 144,906 | 30 | 0.4830 | 0.4651 | 0.4252 | 0.4357 | 0.2267 |

Validation-only linear baselines (no `.pt` saved): `lr_seed42.json` (`random_0.0` Macro-F1: `0.3672`), `lr_ind_seed42.json` (`random_0.0` Macro-F1: `0.3796`).

> **Provenance Caveat:** Only `seed=42` checkpoints are bundled in this repository; seeds `43–46` referenced in `README.md` Phase B results remain on the external Drive snapshot. Also `concat_d76_seed42` has incomplete historical execution log provenance as disclosed in `FROZEN.md` and `BUGS.md`.

### 3.2 Spatial Splits (`data/splits/` — **preserved unmodified**)

7 split CSVs are present. Primary frozen split `optimized_spatial_seed42_cell1.csv`:
- **Samples:** `29,749` (Train: `20,647` / Val: `4,518` / Test: `4,584`)
- **Classes:** `10` (`beverage_spice`, `cereals`, `fruits_nuts`, `leguminous`, `non_crop`, `oilseeds`, `other`, `root_tuber`, `sugar`, `vegetables_melons`)
- **Source Datasets:** `15`
- **1° Spatial Grid Cells:** `174` (`0` shared cells across splits)
- **Geographic Skew Verified:** `reunion-france` holds `2,045 / 4,584` (**44.61%**) of test samples, `193` train samples, and `0` val samples. `mali` (`148`) exists only in validation.

### 3.3 Missing Artifacts (Not Bundled in Repository)

- `data/raw/labels.geojson` — **MISSING** (downloadable from Zenodo `7257688`)
- `data/raw/features.tar.gz` — **MISSING** (downloadable from Zenodo `7257688`)
- `features/arrays/*.h5` — **MISSING** (extracted from `features.tar.gz`)
- `data/processed/cache_seed42_cell1.npz` — **MISSING** (built by `src/build_cache.py` once raw files exist)
- Seeds `43–46` `.pt` checkpoints — **MISSING** (only seed 42 bundled)

---

## 4. Runtime Environment Audit

| Component | Detected Version | Status |
| :--- | :--- | :--- |
| Python | 3.13.5 | Installed (note: `dash` pytest11 plugin fails on `pkg_resources`; use `-p no:dash`) |
| PyTorch | 2.10.0+cpu | Installed (CPU mode — GPU optional) |
| NumPy / Pandas / scikit-learn | 2.4.4 / 3.0.2 / 1.8.0 | Installed |
| FastAPI / Uvicorn / Pydantic | 0.136.1 / 0.46.0 / 2.13.4 | Installed |
| SQLAlchemy / psycopg2 | 2.0.49 / 2.9.12 | Installed |
| requests / httpx / websockets | 2.34.2 / 0.28.1 / 15.0.1 | Installed |
| `h5py` / `mlflow` / `rasterio` / `pystac_client` | **Not installed** | Optional/needed for HDF5 extraction, MLflow UI, GeoTIFF reading |
| Node.js / npm | v22.17.1 / 11.18.0 | Installed |
| PostgreSQL service (`psql`) | Not detected | SQLite local fallback provided alongside PostgreSQL/PostGIS schema |

---

## 5. Remediation Plan (Executed in Subsequent Phases)

1. **Dependencies & Bugs:** Fix `requirements.txt`, resolve `BUGS.md` merge conflict, fix `demo_cli.py` and `apply_mask` tensor handling.
2. **Data Pipeline:** Upgrade `download_data.py`, `build_cache.py`, `make_spatial_split.py`, and add `dataset_quality.py` (with real spatial cell/class analytics working directly on existing split CSVs and full NPZ analytics once built).
3. **Models:** Preserve exact state_dict compatibility for frozen models; add `MissingAwareFusionV2` (`ma_v2`) with sensor-specific temporal encoders, reliability-gated fusion, mask-aware attention pooling, and confidence/calibration utilities.
4. **Training & Tracking:** Upgrade `train.py` with full CLI/programmatic API, per-epoch history, weighted-F1, confusion matrices, versioned experiment dirs, cooperative cancellation, live progress callbacks, and optional local MLflow logging.
5. **Evaluation:** Make `evaluate_final.py` / `evaluate_final_bootstrap.py` repo-relative; add unified `eval_suite.py` covering all 12 missingness scenarios and spatial cell-level bootstrap CIs.
6. **Satellite Module:** Build open STAC ingestion client (Planetary Computer / Earth Search + optional CDSE), Nominatim reverse geocoding, freshness tracking, gap detection, and feature conversion adapter.
7. **FastAPI Backend & Database:** Full modular REST + WebSocket API with SQLAlchemy (PostgreSQL+PostGIS ready, SQLite local dev default).
8. **React + JS Frontend:** Complete 9-page professional geospatial AI platform with Leaflet GPS geolocation, polygon field drawing & area calculation, interactive 12-step missingness lab, real WebSocket training UI, real checkpoint inference, evaluation charts, and research insights.
9. **Testing & Docs:** Expand automated pytest suite, verify Vite production build, smoke-test API endpoints, and produce all required technical documentation.
