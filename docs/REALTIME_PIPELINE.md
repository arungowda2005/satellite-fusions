# Real-Time & Replay Inference Pipeline

This guide covers the live/replay ingestion adapter (`src/realtime_ingest.py`), streaming inference service (`src/realtime_service.py`), CLI (`src/demo_cli.py --live`), and Streamlit showcase UI (`app/streamlit_app.py`).

> **Research guardrail:** All live, replay, and streaming predictions are **unverified outside the frozen `split-v1` test set**. Frozen checkpoints (`checkpoints/*.pt`), `data/processed/cache_seed42_cell1.npz`, `final_v2.bundle`, `final_v2_manifest.txt`, and Phase B/D CSVs are never modified by this pipeline.

---

## 1. Quick Start (Windows PowerShell)

```powershell
# Activate existing virtual environment (or call .\venv\Scripts\python.exe directly)
.\venv\Scripts\python.exe -m pytest -q

# Cached validation-split demo (properly normalized with training stats & masked)
.\venv\Scripts\python.exe -m src.demo_cli

# Replay / file-watch demo against the included synthetic fixture
.\venv\Scripts\python.exe -m src.demo_cli --live --watch-dir data/replay --steps 2

# Offline validation replay with simulated cloudy block (no API quotas)
.\venv\Scripts\python.exe -m src.demo_cli --live --provider cache --scenario cloudy_block --steps 3 --json

# Launch Streamlit Showcase UI
.\venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

---

## 2. Environment Variables (Live API Mode)

Never hardcode credentials. Configure `LiveAPIProvider` strictly via environment variables:

| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `SATFUSION_STAC_URL` | STAC catalog API base URL (e.g., Earth Search `https://earth-search.aws.element84.com/v1`) for S1/S2 scene metadata & `eo:cloud_cover` search. | `""` (disabled) |
| `SATFUSION_FEATURE_API_URL` | Optional HTTP JSON endpoint returning calibrated monthly `(12, 13)` band observations (`VV, VH, B2–B12`) for the requested AOI and date window. | `""` (disabled) |
| `SATFUSION_API_KEY` | Optional Bearer token sent as `Authorization: Bearer <key>`. | `""` |
| `SATFUSION_CLIENT_ID` / `SATFUSION_CLIENT_SECRET` | Reserved optional OAuth credentials for CDSE / Sentinel Hub integrations. | `""` |
| `SATFUSION_REQUEST_TIMEOUT` | HTTP request timeout in seconds. | `15` |
| `SATFUSION_CLOUD_THRESHOLD` | Cloud fraction cutoff above which Sentinel-2 steps are masked (`0`). | `0.4` |

Example PowerShell session:

```powershell
$env:SATFUSION_STAC_URL = "https://earth-search.aws.element84.com/v1"
$env:SATFUSION_CLOUD_THRESHOLD = "0.4"
.\venv\Scripts\python.exe -m src.demo_cli --live --provider live --lat -21.0 --lon 55.5 --steps 1
```

---

## 3. Data Schema & Normalization Provenance

All providers emit `IngestedSample` matching the exact frozen model contract:
- `raw_features`: `(12, 13)` `float32` — `VV, VH` (`0:2`) + `B2, B3, B4, B5, B6, B7, B8, B8A, B9, B11, B12` (`2:13`)
- `mask`: `(12, 2)` `bool` — `True`/`1` = observed, `False`/`0` = missing/cloudy/outage
- `normalized_features`: `(12, 13)` `float32` — normalized using `mean`/`std` and zeroed on masked steps via `src.data.apply_mask`

Normalization provenance (`provenance.norm_source`):
- `"training_cache"` — loaded from `data/processed/cache_seed42_cell1.npz` (default and preferred).
- `"per_scene_fallback"` — logged with a warning only when the training cache is unavailable; predictions in this state are uncalibrated relative to training statistics.

---

## 4. Replay / File-Watch Format

`ReplayFileWatchProvider` reads `.json`, `.ndjson`, `.jsonl`, or `.geojson` files from a file path or directory. Each record can be:
1. A GeoJSON `Feature` (or `FeatureCollection`) with `properties.observations` (list of monthly dicts with `month_index` or `timestamp`, `s1`, `s2`, `cloud_fraction`, `s1_available`, `s2_available`).
2. A compact record with `features` (`12 × 13` matrix) and optional `mask` (`12 × 2` binary matrix) and `cloud_fractions`.

See [sample_stream.ndjson](../data/replay/sample_stream.ndjson) for a synthetic offline demo fixture (clearly marked as non-satellite demo data).

---

## 5. Rate-Limit & Outage Fallback Behavior

- **Unconfigured live endpoints:** Returns a valid all-missing `(12, 13)` / `(12, 2)` masked sample with `fallback_used=True` and an actionable warning listing the missing env vars (or raises if `strict=True`).
- **STAC metadata without pixel extractor:** Queries STAC scene metadata and cloud cover honestly, leaving band arrays masked (`0`) rather than fabricating reflectance values.
- **HTTP 429 (rate limit) / network errors / timeouts:** Caught cleanly, logged with provenance (`fallback_used=True`, `fallback_reason`), and emits finite masked outputs so downstream streaming loops and the UI stay responsive.
- **Complete sensor outage:** `MissingAwareFusion` (`MA`) uses its learned missing tokens and null key so all-zero masks never produce `NaN`/`Inf`.
