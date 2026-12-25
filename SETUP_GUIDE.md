# Complete Setup & Reproducibility Guide

## 1. Prerequisites

- Python `3.11+` (tested on Python `3.13.5` on Windows)
- Node.js `18+` and `npm` (tested on Node `v22.17.1`, npm `11.18.0`)
- Optional: GPU with CUDA PyTorch for faster training (CPU works out of the box)
- Optional: PostgreSQL + PostGIS (SQLite local dev database works automatically with zero setup)

## 2. Install Python Dependencies

```bash
cd satellite-fusions-main
pip install -r requirements.txt
# Optional extras:
# pip install mlflow rasterio pystac-client
```

## 3. Environment Variables (Optional)

Create `.env` if using PostgreSQL/PostGIS or Copernicus CDSE:

```env
DATABASE_URL=postgresql+psycopg2://user:password@localhost:5432/agrisat_fusion
CDSE_CLIENT_ID=
CDSE_CLIENT_SECRET=
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
```

If `DATABASE_URL` is omitted, SQLAlchemy automatically uses `sqlite:///data/platform.db`. For PostgreSQL/PostGIS, apply `backend/app/database/migrations/001_init_postgis.sql`.

## 4. Download, Extract & Preprocess CropHarvest Dataset

```bash
# 1. Download labels.geojson + features.tar.gz from Zenodo 7257688 and safely extract
python -m src.download_data --extract

# 2. Build processed feature cache NPZ (train-only normalization) + quality JSON
python -m src.build_cache \
  --split data/splits/optimized_spatial_seed42_cell1.csv \
  --features features/arrays \
  --out data/processed/cache_seed42_cell1.npz
```

## 5. Train Models (CLI)

```bash
python -m src.train --model s2only --seed 42 --epochs 40
python -m src.train --model concat --seed 42 --epochs 40
python -m src.train --model ma --seed 42 --epochs 40
python -m src.train --model ma_v2 --seed 42 --epochs 40
```

## 6. Evaluate Models

```bash
# Validation evaluation across 14 missingness scenarios
python -m src.eval_suite --split val --mask-seed 1234

# Locked test evaluation (explicit lock flag required)
python -m src.eval_suite --split test --allow-test --mask-seed 5678
```

## 7. Launch Full-Stack Application

**Terminal 1 — FastAPI Backend (`:8000`):**
```bash
uvicorn backend.app.main:app --reload --port 8000
```

**Terminal 2 — React + Vite Frontend (`:5173`):**
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. API docs live at `http://localhost:8000/docs`.

## 8. Run Automated Tests

```bash
python -m pytest -p no:dash -v
```
*(Note: `-p no:dash` avoids a global Python 3.13 `dash`/`pkg_resources` pytest11 conflict if `dash` is installed globally.)*
