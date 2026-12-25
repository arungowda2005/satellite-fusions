# AgriSat Fusion — Missing-Aware Multi-Sensor Fusion for Agricultural Satellite Time-Series

![Python](https://img.shields.io/badge/Python-3.10--3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20CPU%2FGPU-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-Vite%20%2B%20Tailwind-2563EB?logo=react&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?logo=docker&logoColor=white)

A complete, portable, research-grade agricultural Earth-observation AI platform implementing **Missing-Aware Multi-Sensor Fusion** across multi-temporal **Sentinel-1 SAR (`VV, VH`)** and **Sentinel-2 optical (`B2–B12`)** observations for 10-class crop classification under incomplete satellite data.

---

## What AgriSat Fusion Does

- **Satellite Explorer:** Search real Sentinel-1 & Sentinel-2 scenes via Microsoft Planetary Computer STAC (with Earth Search / CDSE support), view True-Colour RGB, False-Colour, NDVI, VV, VH, and VH/VV rasters, draw field polygons, and share the selected Area of Interest (AOI) with Crop Recommendations.
- **Dataset Management:** Download, checksum-verify, safely extract, and preprocess the public CropHarvest dataset (`Zenodo 7257688`) into spatially separated train/val/test caches (`29,749 × 12 × 13`).
- **Missingness Lab:** Simulate 15 missing-observation scenarios (complete, random 10/30/50/70%, consecutive S2 gaps, full S1/S2 outages, partial sensors, periodic/dual bursts, custom masks).
- **Model Training & Experiment Tracker:** Real background PyTorch training with live WebSocket telemetry (+ 4s HTTP polling fallback), early stopping, checkpoint saving, and versioned experiment history.
- **Crop Classification Studio:** Real PyTorch inference with uncertainty metrics across the 10 dataset crop categories.
- **Crop Recommendations & Cost Analysis:** Transparent rule-based agronomic recommendations using real NASA POWER climate + ISRIC SoilGrids v2 topsoil data (separate from satellite classification), plus INR cultivation cost calculator using GoI 2024–25 MSP/FRP reference figures.

---

## Quick Start (Windows — No Coding Experience Required)

### Option 1: Docker Desktop (Recommended — Primary Method)

**Prerequisites:** [Docker Desktop for Windows](https://www.docker.com/products/docker-desktop/) (free) and ~10 GB free disk space (no GPU required).

1. Extract the project ZIP to any folder (e.g., `D:\AgriSat-Fusion`).
2. Open **Docker Desktop** and wait until the bottom-left says **"Engine running"**.
3. Double-click **`setup.bat`** (first time only — builds CPU-first Docker images; takes ~3–8 minutes).
4. Double-click **`run.bat`** — starts the platform, waits for health checks, prints a status summary, and opens **`http://localhost:3000`**.
5. To stop safely later, double-click **`stop.bat`** (all datasets, database, and trained models are preserved).
6. To rebuild after code changes, double-click **`update.bat`**.

### Option 2: Native Windows (Without Docker)

**Prerequisites:**
- **Python `3.11` or `3.12`** (supported: `3.10–3.13`) from [python.org](https://www.python.org/downloads/) — **check "Add python.exe to PATH"** during install.
- **Node.js `20` or `22 LTS`** (supported: `18+`) from [nodejs.org](https://nodejs.org/).

1. Extract the project ZIP to any folder.
2. Double-click **`install.bat`** (creates `.venv\`, installs Python + Node packages, initializes SQLite DB).
3. Double-click **`run_local.bat`** (starts FastAPI + React and opens **`http://localhost:5173`**).
4. Double-click **`stop_local.bat`** when finished (cleanly stops tracked processes without orphans).

For Linux/macOS, GPU override, offline bundles, and env variables, see **[DEPLOYMENT.md](DEPLOYMENT.md)**.

---

## Setting Up the Real Dataset

The 1.9 GB CropHarvest archive is **not baked into Docker images**. You can start the app even before downloading the dataset — missing-dataset features will clearly tell you what is needed.

**In the UI:** Open **Dataset Management** → click **Download & Extract**, then **Build Cache NPZ**.

**Or from a terminal:**
```bat
:: Check current status
python scripts\setup_dataset.py status

:: Copy from an existing backup folder or USB drive
python scripts\setup_dataset.py copy --source "E:\CropHarvest-Backup"

:: Or download directly from Zenodo (record 7257688) with MD5 check + safe extraction
python scripts\setup_dataset.py download

:: Build the validated NPZ cache
python scripts\setup_dataset.py build-cache

:: Quick real-data CPU inference smoke test (not a full training experiment)
python scripts\setup_dataset.py smoke-test
```

---

## How to Train & Classify

1. Ensure `data/processed/cache_seed42_cell1.npz` exists (see above).
2. Open **Model Training** in the web UI.
3. Choose an architecture (`s2only`, `concat`, `ma`, or `ma_v2`), hyperparameters (`d`, epochs, batch size, learning rate, optimizer), and optionally select a **compatible** checkpoint to resume from.
4. Click **Start Training** and monitor live loss/F1 curves via WebSocket + automatic HTTP polling.
5. Open **Crop Classification** to run inference on any validation sample or uploaded `.npz`/`.npy`/`.csv`/`.json`/`.h5` file under any missingness scenario.

---

## Where Outputs Are Saved (Persisted Across Restarts & Rebuilds)

- **Raw dataset:** `data/raw/` (`labels.geojson`, `features.tar.gz`)
- **Extracted HDF5 arrays:** `features/arrays/*.h5`
- **Processed NPZ caches:** `data/processed/`
- **Frozen checkpoints (never overwritten):** `checkpoints/`
- **Newly trained experiments:** `experiments/<experiment_id>/`
- **Application database (SQLite WAL):** `data/platform.db`
- **Logs:** `logs/backend.log`
- **Portable ZIP bundles:** `bundles/` (via `python scripts\package_bundle.py --mode app|full`)

---

## Troubleshooting

Double-click **`scripts\diagnostics.bat`** or run:

```bat
:: Check live platform status
python scripts\status.py --frontend-url http://localhost:3000

:: Clean portability checks
python scripts\verify_portability.py

:: View Docker logs
docker compose logs -f backend
docker compose logs -f frontend
```

- **Docker says daemon not running:** Open Docker Desktop and wait for **"Engine running"**.
- **Port conflict (`3000`, `5173`, `8000`):** Change `FRONTEND_PORT` / `BACKEND_PORT` in `.env` or run `stop_local.bat`.
- **No internet:** Locally stored datasets, training, evaluation, classification, and cost calculations work offline; live Satellite Explorer STAC imagery, reverse geocoding, NASA POWER climate, and SoilGrids require internet access.

---

## Model Architectures & Frozen Test Results (Phase B Reference)

- `s2only`: Sentinel-2-only Transformer baseline (`102,282` params at `d=64`)
- `concat`: Early Concatenation Transformer baseline (`102,410` params at `d=64`, `143,498` at `d=76`)
- `ma`: Missing-Aware Cross-Attention Fusion v1 (`144,906` params at `d=64`, frozen)
- `ma_v2`: Enhanced Missing-Aware Fusion (Conv1d temporal blocks, sensor-type embeddings, reliability-gated fusion, mask-aware attention pooling)

Five paired seeds (`42–46`), locked 1° spatial test split (`4,584` samples across `46` cells; `reunion-france` = `44.61%` of test), `mask_seed=5678`, 2,000-replicate paired sample and cell bootstraps:

| Condition | Concat Macro-F1 (mean ± std) | MA-v1 Macro-F1 (mean ± std) | Δ (MA − Concat) | Sample 95% CI | Cell 95% CI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `random_0.0` | `0.3677 ± 0.0071` | `0.3668 ± 0.0285` | `-0.0009` | `[-0.0076, +0.0059]` | `[-0.0205, +0.0061]` |
| `random_0.3` | `0.3504 ± 0.0051` | `0.3465 ± 0.0239` | `-0.0039` | `[-0.0105, +0.0032]` | `[-0.0138, +0.0059]` |
| `random_0.5` | `0.3259 ± 0.0024` | `0.3155 ± 0.0214` | `-0.0104` | `[-0.0180, -0.0032]` (**Yes**) | `[-0.0172, +0.0004]` |
| `random_0.7` | `0.2684 ± 0.0065` | `0.2652 ± 0.0132` | `-0.0033` | `[-0.0103, +0.0036]` | `[-0.0112, +0.0070]` |
| `block_0.5` | `0.3254 ± 0.0099` | `0.3036 ± 0.0212` | `-0.0218` | `[-0.0294, -0.0147]` (**Yes**) | `[-0.0339, -0.0046]` (**Yes**) |
| `no_s1_0.0` | `0.3466 ± 0.0145` | `0.3365 ± 0.0328` | `-0.0100` | `[-0.0159, -0.0044]` (**Yes**) | `[-0.0269, -0.0023]` (**Yes**) |
| `no_s2_0.0` | `0.1949 ± 0.0067` | `0.1988 ± 0.0086` | `+0.0039` | `[-0.0029, +0.0108]` | `[-0.0044, +0.0133]` |

**Honest takeaway:** `Concat` outperformed `MA-v1` in **6 of 7** conditions with lower seed variance; under the conservative 46-cell bootstrap, `block_0.5` and `no_s1_0.0` exclude zero (both favoring `Concat`). Removing Sentinel-2 degrades Macro-F1 by ~46–47%, vs. ~6–8% when removing Sentinel-1.

---

## Documentation Index

- [DEPLOYMENT.md](DEPLOYMENT.md) — Docker Compose, GPU override, native Windows, offline bundles, troubleshooting
- [AUDIT_REPORT.md](AUDIT_REPORT.md) & [FUNCTIONALITY_AUDIT.md](FUNCTIONALITY_AUDIT.md)
- [ARCHITECTURE.md](ARCHITECTURE.md) & [MODEL_METHODOLOGY.md](MODEL_METHODOLOGY.md)
- [DATASET_GUIDE.md](DATASET_GUIDE.md) & [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md)
- [TRAINING_GUIDE.md](TRAINING_GUIDE.md) & [API_DOCUMENTATION.md](API_DOCUMENTATION.md)
- [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) & [FROZEN.md](FROZEN.md)
