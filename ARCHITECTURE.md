# Platform Architecture

## 1. High-Level System Overview

```mermaid
flowchart LR
    User["User Browser (React + Vite + Leaflet)"] -->|REST + Axios| API["FastAPI Backend (:8000)"]
    User -->|WebSocket /ws/training/id| API
    User -->|Geolocation API| BrowserGPS["Browser GPS (Explicit Consent)"]

    API --> Services["Service Layer (dataset / model / training / analytics)"]
    Services --> ML["PyTorch ML Core (src/models.py, src/train.py, src/data.py)"]
    Services --> DB["SQLAlchemy ORM (PostgreSQL+PostGIS or SQLite fallback)"]
    Services --> Sat["Open STAC Client (Earth Search / Planetary Computer / CDSE)"]
    Services --> Geo["OpenStreetMap Nominatim Geocoding"]
    ML --> Tracker["Local MLflow / JSON Experiment Registry"]
    ML --> FS["Filesystem (checkpoints/ frozen + experiments/ versioned)"]
```

## 2. Directory Structure

```text
satellite-fusions-main/
├── src/                        # Preserved & enhanced PyTorch/research core
│   ├── data.py                 # Cache loading, normalization, 12+ missingness scenarios
│   ├── models.py               # S2-only, Concat, MA-v1 (frozen), MA-v2 (enhanced)
│   ├── train.py                # Reproducible trainer with live callbacks & cancellation
│   ├── eval_suite.py           # Unified multi-scenario evaluator + spatial bootstrap
│   ├── evaluate_final.py       # Repo-relative final test evaluator (locked)
│   ├── evaluate_final_bootstrap.py
│   ├── download_data.py        # Zenodo downloader (retries, MD5/SHA256, safe tar extract)
│   ├── build_cache.py          # HDF5 -> versioned NPZ cache + quality JSON report
│   ├── make_spatial_split.py   # Simulated-annealing spatial splitter (overwrite-guarded)
│   ├── dataset_quality.py      # Split CSV + cache quality/leakage analytics
│   ├── mlflow_utils.py         # Optional local MLflow tracker with JSON fallback
│   └── demo_cli.py             # Fixed CLI inference demo
├── backend/app/                # Modular FastAPI application
│   ├── main.py                 # Entrypoint, lifespan seeding, CORS, routers
│   ├── core/                   # Settings & structured logging
│   ├── database/               # SQLAlchemy models, SQLite fallback, PostGIS DDL migration
│   ├── schemas/                # Pydantic request/response contracts
│   ├── satellite/              # STAC search, Nominatim geocoding, feature upload parser
│   ├── services/               # Dataset, model, training, analytics services
│   └── api/routes/             # REST & WebSocket route modules
├── frontend/                   # Pure JavaScript React + Vite + Tailwind + Leaflet + Recharts
│   └── src/
│       ├── api/client.js       # Axios & WebSocket helpers
│       ├── components/         # Layout & scientific UI primitives
│       └── pages/              # 9 complete platform pages
├── checkpoints/                # FROZEN v1 checkpoints & metadata (never overwritten)
├── data/splits/                # FROZEN spatial split CSVs (never overwritten)
├── experiments/                # Versioned directory for new training runs
├── results/                    # Versioned evaluation outputs
├── tests/                      # Unit & integration pytest suite
└── AUDIT_REPORT.md             # Phase 1 complete repository audit
```

## 3. Data & Control Flow Guarantees

1. **Frozen Artifact Protection:** `checkpoints/` and `data/splits/optimized_spatial_seed42_cell1.csv` are never overwritten by training, preprocessing, or splitting commands.
2. **Leakage Prevention:** Normalization statistics (`mean`, `std`) are computed exclusively on the `train` split. `test` split is locked behind explicit flags and never used during training or checkpoint selection.
3. **Database & Storage Separation:** Structured metadata, regions, acquisitions, jobs, experiments, and predictions live in PostgreSQL/PostGIS (or SQLite local dev fallback). Large `.npz`, `.h5`, and `.pt` files remain on the filesystem.
4. **Honest GPS vs. Satellite Separation:** Browser GPS captures the user's current position strictly upon button click; Sentinel STAC search queries scenes covering the selected target field/polygon and reports real acquisition timestamps and freshness.
