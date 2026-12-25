"""Centralized configuration for the Agricultural Satellite Intelligence Platform backend."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _path_from_env(name: str, default: Path) -> Path:
    val = os.environ.get(name, "").strip()
    if not val:
        return default
    p = Path(val)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


DATA_DIR = _path_from_env("DATA_DIR", REPO_ROOT / "data")
RAW_DIR = _path_from_env("RAW_DIR", DATA_DIR / "raw")
SPLITS_DIR = _path_from_env("SPLITS_DIR", DATA_DIR / "splits")
PROCESSED_DIR = _path_from_env("PROCESSED_DIR", DATA_DIR / "processed")
RUNTIME_DIR = _path_from_env("RUNTIME_DIR", DATA_DIR / "runtime")
FEATURES_DIR = _path_from_env("FEATURES_DIR", REPO_ROOT / "features")
CHECKPOINTS_DIR = _path_from_env("CHECKPOINTS_DIR", REPO_ROOT / "checkpoints")
EXPERIMENTS_DIR = _path_from_env("EXPERIMENTS_DIR", REPO_ROOT / "experiments")
RESULTS_DIR = _path_from_env("RESULTS_DIR", REPO_ROOT / "results")
LOGS_DIR = _path_from_env("LOGS_DIR", REPO_ROOT / "logs")
DEFAULT_SPLIT_CSV = SPLITS_DIR / "optimized_spatial_seed42_cell1.csv"
DEFAULT_CACHE_NPZ = PROCESSED_DIR / "cache_seed42_cell1.npz"

for _d in (DATA_DIR, RAW_DIR, SPLITS_DIR, PROCESSED_DIR, RUNTIME_DIR, FEATURES_DIR, CHECKPOINTS_DIR, EXPERIMENTS_DIR, RESULTS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Database: PostgreSQL+PostGIS via DATABASE_URL, or SQLite local development fallback.
DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    f"sqlite:///{(DATA_DIR / 'platform.db').as_posix()}",
)

# CORS origins for React frontend (Docker Nginx + Vite local dev).
CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173,http://localhost:3000,http://127.0.0.1:3000,http://localhost:8080,http://127.0.0.1:8080,http://localhost,http://127.0.0.1",
    ).split(",")
    if origin.strip()
]

# Optional Copernicus Data Space Ecosystem (CDSE) credentials.
CDSE_CLIENT_ID = os.environ.get("CDSE_CLIENT_ID", "")
CDSE_CLIENT_SECRET = os.environ.get("CDSE_CLIENT_SECRET", "")
CDSE_USERNAME = os.environ.get("CDSE_USERNAME", "")
CDSE_PASSWORD = os.environ.get("CDSE_PASSWORD", "")

# Free open STAC catalog endpoints (no paid API required).
STAC_EARTH_SEARCH_URL = os.environ.get(
    "STAC_EARTH_SEARCH_URL",
    "https://earth-search.aws.element84.com/v1",
)
STAC_PLANETARY_COMPUTER_URL = os.environ.get(
    "STAC_PLANETARY_COMPUTER_URL",
    "https://planetarycomputer.microsoft.com/api/stac/v1",
)
CDSE_STAC_URL = os.environ.get(
    "CDSE_STAC_URL",
    "https://catalogue.dataspace.copernicus.eu/stac",
)
NOMINATIM_URL = os.environ.get(
    "NOMINATIM_URL",
    "https://nominatim.openstreetmap.org",
)
USER_AGENT = os.environ.get(
    "PLATFORM_USER_AGENT",
    "AgriSatFusionResearchPlatform/1.0 (academic missing-aware multi-sensor fusion)",
)

# Known class names verified from optimized_spatial_seed42_cell1.csv
DEFAULT_CLASSES = [
    "beverage_spice",
    "cereals",
    "fruits_nuts",
    "leguminous",
    "non_crop",
    "oilseeds",
    "other",
    "root_tuber",
    "sugar",
    "vegetables_melons",
]

BAND_NAMES = [
    "VV", "VH",
    "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B9", "B11", "B12",
]
