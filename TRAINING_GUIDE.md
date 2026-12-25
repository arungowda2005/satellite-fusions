# Training Guide

## 1. Prerequisites

Ensure the real processed cache exists at `data/processed/cache_seed42_cell1.npz`. (See `DATASET_GUIDE.md`.)

## 2. CLI Training Commands

Train frozen baseline architecture comparison or enhanced `ma_v2`:

```bash
# Model A: Sentinel-2 Only
python -m src.train --model s2only --d 64 --seed 42 --epochs 40 --moddrop 0.1

# Model B: Early Concatenation
python -m src.train --model concat --d 64 --seed 42 --epochs 40 --moddrop 0.1

# Model C (v1): Missing-Aware Cross-Attention Fusion
python -m src.train --model ma --d 64 --seed 42 --epochs 40 --moddrop 0.1

# Model C (v2): Enhanced Reliability-Gated Fusion with Optional S2 Block Augmentation
python -m src.train --model ma_v2 --d 64 --seed 42 --epochs 40 --moddrop 0.1 --block_prob 0.3
```

Outputs are written to versioned directories under `experiments/<exp_id>/` (never overwriting `checkpoints/`).

## 3. Training via Web UI (React + WebSocket)

1. Start FastAPI backend (`uvicorn backend.app.main:app --reload --port 8000`).
2. Start React frontend (`npm run dev` inside `frontend/`).
3. Open **Model Training** (`/training`), configure hyperparameters, click **Start Training**.
4. Live epoch loss, validation Macro-F1, and balanced accuracy stream over `/ws/training/{job_id}`.
5. Click **Stop** to send a cooperative cancellation signal safely.

## 4. Optional Local MLflow Tracking

Install MLflow (`pip install mlflow`) to automatically record parameters, epoch curves, and checkpoint artifacts under `./mlruns/`. View runs with:

```bash
mlflow ui --backend-store-uri ./mlruns
```

When MLflow is not installed, runs are automatically tracked via JSON files + the SQLite/PostgreSQL database.
