# API Documentation

Interactive OpenAPI/Swagger documentation is available live at `http://localhost:8000/docs` when FastAPI is running.

## Endpoints Overview

| Group | Method & Path | Description |
| :--- | :--- | :--- |
| Health | `GET /api/health` | Runtime device, PyTorch version, DB dialect, MLflow, cache & checkpoint status. |
| Analytics | `GET /api/analytics/overview` | Aggregated dashboard KPIs, class counts, robustness curves, recent activity. |
| Analytics | `GET /api/analytics/insights` | Empirical findings computed from saved JSONs & split CSV + limitations. |
| Datasets | `GET /api/datasets/overview` | Raw files, HDF5 count, caches, available splits. |
| Datasets | `GET /api/datasets/quality?split_file=...` | Full quality report incl. 174 real spatial cell centroids & Haversine leakage distances. |
| Datasets | `POST /api/datasets/download` | Start background CropHarvest download & safe extraction job. |
| Datasets | `POST /api/datasets/preprocess` | Start background HDF5 -> NPZ cache build job. |
| Datasets | `GET /api/datasets/jobs` / `/{job_id}` | Background data job status & progress. |
| Satellite | `GET /api/satellite/providers` | Supported open STAC catalogs (Earth Search, Planetary Computer, CDSE). |
| Satellite | `POST /api/satellite/search` | Search real Sentinel-1 & Sentinel-2 STAC scene metadata + 12-bin coverage. |
| Satellite | `POST /api/satellite/reverse-geocode` | Reverse geocode lat/lon via OpenStreetMap Nominatim. |
| Satellite | `POST /api/satellite/geocode` | Forward place search via Nominatim. |
| Satellite | `GET /api/satellite/regions` / `/acquisitions` | Persisted geographic regions and STAC metadata records. |
| Models | `GET /api/models` / `/architectures` / `/checkpoints` | Architecture specs & discovered checkpoints. |
| Models | `GET /api/models/val-samples` | Validation sample metadata (requires local NPZ cache). |
| Missingness | `GET /api/missingness/scenarios` | List all 15 supported missingness scenarios. |
| Missingness | `POST /api/missingness/simulate` | Generate deterministic `(12, 2)` mask & gap statistics. |
| Training | `POST /api/training/start` | Start real background PyTorch training job. |
| Training | `POST /api/training/{job_id}/stop` | Send cooperative cancellation signal. |
| Training | `GET /api/training/jobs` / `/{job_id}` | List / inspect training jobs. |
| Training | `WS /ws/training/{job_id}` | Real-time epoch metrics & completion stream. |
| Inference | `POST /api/inference/predict` | Run real PyTorch inference (JSON features or `val_sample_index`). |
| Inference | `POST /api/inference/predict-file` | Upload `.npz`, `.npy`, `.csv`, or `.json` `(12, 13)` features for inference. |
| Inference | `GET /api/inference/history` | Recent classification records from database. |
| Evaluation | `GET /api/evaluation/summary` | Validation checkpoint comparisons + Phase B frozen test reference. |
| Evaluation | `POST /api/evaluation/run` | Execute 14-scenario evaluation suite (`test` requires explicit `allow_test: true`). |
| Experiments | `GET /api/experiments` | Combined frozen metadata + DB training experiment registry. |
