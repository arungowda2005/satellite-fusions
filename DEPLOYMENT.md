# AgriSat Fusion — Portable Deployment Guide

This guide covers moving, installing, running, updating, backing up, and troubleshooting **AgriSat Fusion** on any compatible Windows laptop (primary), as well as Linux/macOS machines.

---

## 1. Architecture Overview (Minimal Containers)

Docker Compose runs **only 2 containers** — no unnecessary database server is added:

| Service | Container | Base Image | Port (default) | Responsibility |
| :--- | :--- | :--- | :---: | :--- |
| `backend` | `agrisat-backend` | `python:3.11-slim` (CPU PyTorch) | `8000` | FastAPI REST + WebSocket API, PyTorch ML engine, STAC/imagery proxy, SQLite WAL DB |
| `frontend` | `agrisat-frontend` | `node:22-alpine` → `nginx:1.27-alpine` | `3000` | React production build + Nginx reverse proxy (`/api/`, `/ws/`, `/docs`, unbuffered PNG streaming) |

### Why SQLite instead of PostgreSQL?
The application natively runs on **SQLite WAL** (`data/platform.db`) persisted directly on your host drive via bind mount. This avoids running an unnecessary Postgres container on student laptops while keeping PostgreSQL+PostGIS ready via `DATABASE_URL` and `backend/app/database/migrations/001_init_postgis.sql`.

---

## 2. System Requirements

### Method A: Docker Desktop (Recommended)
- **OS:** Windows 10/11 (64-bit with WSL 2), macOS 12+, or Linux
- **Software:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) (with Docker Compose v2)
- **RAM:** 8 GB minimum (16 GB recommended for model training)
- **Disk Space:**
  - Application-only (code + Docker images): **~4–6 GB**
  - With full CropHarvest dataset + extracted HDF5 + NPZ cache + checkpoints: **~10–12 GB**
- **GPU:** **Not required.** CPU is the default supported runtime.

### Method B: Native Windows (No Docker Required)
- **Python:** `3.10` – `3.13` (recommended: `3.11` or `3.12`) — check **"Add python.exe to PATH"** during install
- **Node.js:** `18 LTS` or newer (recommended: `20` or `22 LTS`)
- **Disk Space:** ~3–4 GB (app + venv + node_modules), ~10 GB with dataset

---

## 3. One-Command Windows Setup (Docker — Primary)

1. Copy and extract the project ZIP into any folder (for example `D:\AgriSat-Fusion`).
2. Start **Docker Desktop** and wait until it shows **"Engine running"**.
3. Double-click **`setup.bat`**.
   - Verifies Docker CLI, Docker Compose v2, Docker engine, and disk space.
   - Copies `.env.example` → `.env` if not already present.
   - Checks ports `3000` and `8000` and creates persistent directories.
   - Builds the CPU-first backend and frontend images (datasets stay outside image layers).
4. Double-click **`run.bat`**.
   - Starts both containers, waits for `/api/health` to return HTTP `200`.
   - Prints a full status summary (Frontend, Backend, DB, Dataset, Cache, Checkpoints, SSL).
   - Opens `http://localhost:3000` in your browser.
5. Double-click **`stop.bat`** when finished (all datasets, DB, AOI, and checkpoints are preserved).
6. Double-click **`update.bat`** after pulling or editing code to rebuild images without deleting data.

> **Note:** All `.bat` scripts keep the terminal window open (`pause`) when an error happens and print the exact failure and corrective action.

### Optional NVIDIA GPU Mode (Docker)
If the laptop has an NVIDIA GPU + **NVIDIA Container Toolkit** installed:
```bat
set TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

---

## 4. Native Windows Setup (Without Docker)

1. Install Python (`3.11` or `3.12`, with PATH enabled) and Node.js (`20` or `22 LTS`).
2. Double-click **`install.bat`**.
   - Creates `.venv\`, installs `requirements.txt`, installs `frontend\` packages (using `NODE_OPTIONS=--use-system-ca` for Windows TLS compatibility), initializes `data\platform.db`, and checks dataset status.
3. Double-click **`run_local.bat`**.
   - Verifies ports `8000` and `5173` are free.
   - Launches backend (`http://127.0.0.1:8000`) and frontend (`http://localhost:5173`), tracks PIDs in `logs\*.pid`, waits for backend health, prints status summary, and opens the browser.
4. Double-click **`stop_local.bat`** to terminate both processes cleanly without leaving orphans.

---

## 5. Linux / macOS Quick Commands

```bash
cp .env.example .env
mkdir -p data/raw data/splits data/processed data/runtime features/arrays checkpoints experiments results logs
docker compose up -d --build
python3 scripts/status.py --frontend-url http://127.0.0.1:3000 --backend-url http://127.0.0.1:8000
# Stop safely:
docker compose down
```

---

## 6. Persistent Storage Layout

All runtime and research data live on the host drive — **rebuilding or deleting containers NEVER deletes them**:

| Host Path | Container Path | Contents |
| :--- | :--- | :--- |
| `./data/raw/` | `/app/data/raw/` | Downloaded CropHarvest archives (`labels.geojson`, `features.tar.gz`) |
| `./data/splits/` | `/app/data/splits/` | Frozen spatial split CSVs (`optimized_spatial_seed42_cell1.csv`) |
| `./data/processed/` | `/app/data/processed/` | Verified NPZ caches (`cache_seed42_cell1.npz`) + `.quality.json` |
| `./data/runtime/` | `/app/data/runtime/` | Runtime temp/scratch files |
| `./data/platform.db` | `/app/data/platform.db` | SQLite WAL DB (jobs, experiments, active AOI, recommendations, economics) |
| `./features/arrays/` | `/app/features/arrays/` | Extracted HDF5 temporal arrays (70,213 files) |
| `./checkpoints/` | `/app/checkpoints/` | Frozen research checkpoints (`.pt` + `.json`) |
| `./experiments/` | `/app/experiments/` | Newly trained experiment checkpoints & histories |
| `./results/` | `/app/results/` | Evaluation exports & bootstrap outputs |
| `./logs/` | `/app/logs/` | Rotating `backend.log` and local `*.pid` files |

---

## 7. Dataset Portability (Outside Docker Images)

The 1.9 GB CropHarvest archive and 70,213 HDF5 files are **excluded from Docker images** via `.dockerignore`. If missing, the platform still starts cleanly and clearly marks dataset-dependent features unavailable until setup completes.

Use `scripts/setup_dataset.py` (inside Docker or local `.venv`):

```bat
:: Check dataset readiness
python scripts\setup_dataset.py status

:: Option A — Copy an already-downloaded dataset from a USB drive or another folder
python scripts\setup_dataset.py copy --source "E:\CropHarvest-Backup"

:: Option B — Download official public CropHarvest files from Zenodo record 7257688 (MD5 checked + safe extract)
python scripts\setup_dataset.py download

:: Option C — Build the validated NPZ cache from extracted HDF5 arrays
python scripts\setup_dataset.py build-cache

:: Verify real CPU inference on one validation sample (smoke test, NOT a research experiment)
python scripts\setup_dataset.py smoke-test
```

Inside Docker, run the same commands without installing Python locally:
```bat
docker compose exec backend python scripts/setup_dataset.py status
docker compose exec backend python scripts/setup_dataset.py download
docker compose exec backend python scripts/setup_dataset.py build-cache
```

---

## 8. Creating Portable Bundles to Share

Use `scripts/package_bundle.py`:

| Mode | Command | Approximate Size | What is Included |
| :--- | :--- | :---: | :--- |
| **Application-only ZIP** | `python scripts\package_bundle.py --mode app` | ~18 MB uncompressed (smaller zipped) | Source code, Dockerfiles, scripts, `.env.example`, docs, frozen split CSVs & JSON metadata. Excludes datasets, `.pt` weights, `node_modules`, `.venv`, DB. |
| **Full offline bundle** | `python scripts\package_bundle.py --mode full` | ~178 MB uncompressed (verified on current repo; excludes 70k extracted `.h5` files by default) | Everything above + verified `data/raw/`, `data/processed/`, `checkpoints/`, `experiments/`. Recreate `features/arrays/` on the target laptop by extracting `features.tar.gz` (add `--include-features` to bundle them directly). |

Add `--dry-run` first to preview file counts, missing-artifact warnings, and free disk space:
```bat
python scripts\package_bundle.py --mode full --dry-run
```

> **Note:** Satellite Explorer (STAC search + live Sentinel-1/2 imagery), reverse geocoding, NASA POWER climate, and ISRIC SoilGrids v2 require internet access even when running from a full offline bundle.

---

## 9. Environment Variables Reference (`.env`)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `BACKEND_PORT` | `8000` | Host port mapped to FastAPI backend |
| `FRONTEND_PORT` | `3000` | Host port mapped to Nginx frontend (Docker) |
| `TORCH_INDEX_URL` | `.../whl/cpu` | PyTorch wheel index during Docker build (`cu124` for optional GPU) |
| `DATABASE_URL` | `sqlite:///.../data/platform.db` | SQLite WAL (default) or PostgreSQL+PostGIS connection URI |
| `DATA_DIR` / `RAW_DIR` / `PROCESSED_DIR` / `FEATURES_DIR` / `CHECKPOINTS_DIR` / `EXPERIMENTS_DIR` / `RESULTS_DIR` / `LOGS_DIR` | repo-relative | Override persistent storage roots |
| `LOG_TO_FILE` | `true` | Enable rotating file logging to `logs/backend.log` |
| `CORS_ORIGINS` | localhost `3000,5173,8080` | Allowed browser origins |
| `CDSE_CLIENT_ID` / `CDSE_CLIENT_SECRET` | empty | Optional free Copernicus Data Space credentials |
| `VITE_API_BASE_URL` / `VITE_BACKEND_URL` | `/api` / empty | Optional remote-deployment frontend overrides |

---

## 10. Diagnostics & Troubleshooting

Run **`scripts\diagnostics.bat`** at any time (or run commands below):

| Action | Docker | Native Local |
| :--- | :--- | :--- |
| Platform status summary | `python scripts\status.py --frontend-url http://localhost:3000` | `python scripts\status.py --frontend-url http://localhost:5173` |
| View backend logs | `docker compose logs -f backend` | `Get-Content logs\backend.log -Tail 50` |
| View frontend logs | `docker compose logs -f frontend` | Check minimized frontend console window |
| View training / job logs | `docker compose logs --tail=100 backend` or `logs\backend.log` | `Get-Content logs\backend.log -Tail 100` |
| Restart cleanly | `stop.bat` then `run.bat` | `stop_local.bat` then `run_local.bat` |
| Run portability verifier | `docker compose exec backend python scripts/verify_portability.py` | `.venv\Scripts\python.exe scripts\verify_portability.py` |

Common issues:
- **Port already in use (`3000`, `5173`, `8000`):** Change `FRONTEND_PORT` / `BACKEND_PORT` in `.env` (Docker) or run `stop_local.bat` (local).
- **Docker daemon not running:** Open Docker Desktop and wait for **"Engine running"**.
- **Antivirus / corporate SSL errors during `npm install` or STAC search:** Native scripts automatically set `NODE_OPTIONS=--use-system-ca` and backend injects the native Windows CA store via `truststore` (strict TLS stays enabled — `verify=False` is never used).
- **Dataset missing (`0 caches`):** Run `python scripts\setup_dataset.py download` or `copy --source <path>`.
