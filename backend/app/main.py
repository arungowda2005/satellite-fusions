"""FastAPI application entrypoint for the Agricultural Satellite Intelligence Platform."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.core.ssl_setup import init_ssl_truststore

# Inject native OS certificate store BEFORE importing/using HTTP clients.
init_ssl_truststore()

from backend.app.api.routes import (
    analytics,
    aoi,
    datasets,
    economics,
    evaluation,
    experiments,
    health,
    inference,
    missingness,
    models_routes,
    recommendations,
    satellite,
    training,
)
from backend.app.core.config import CORS_ORIGINS
from backend.app.core.logging import get_logger
from backend.app.database.db import init_db
from backend.app.services.dataset_service import seed_dataset_records
from backend.app.services.model_service import seed_models_registry

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    log.info("Initializing database schema and seeding verified repository metadata...")
    init_db()
    seed_dataset_records()
    seed_models_registry()
    from backend.app.services.dataset_service import recover_stale_jobs
    recover_stale_jobs()
    # Pre-warm spatial split quality cache in background so first Dataset page load is instant
    import threading
    from backend.app.services.dataset_service import get_cached_split_quality
    def _prewarm():
        try:
            get_cached_split_quality()
            log.info("Pre-warmed spatial split quality cache.")
        except Exception as exc:
            log.warning("Pre-warm skipped: %s", exc)
    threading.Thread(target=_prewarm, daemon=True).start()
    log.info("Backend ready.")
    yield
    log.info("Shutting down AgriSat Fusion backend cleanly.")


app = FastAPI(
    title="AgriSat Fusion Intelligence Platform API",
    description=(
        "Research-grade FastAPI backend for Deep Learning-Based Missing-Aware Multi-Sensor Fusion "
        "(Sentinel-1 SAR + Sentinel-2 Optical) on Agricultural Satellite Time-Series."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(aoi.router)
app.include_router(analytics.router)
app.include_router(datasets.router)
app.include_router(satellite.router)
app.include_router(models_routes.router)
app.include_router(missingness.router)
app.include_router(training.router)
app.include_router(inference.router)
app.include_router(evaluation.router)
app.include_router(experiments.router)
app.include_router(recommendations.router)
app.include_router(economics.router)


@app.get("/")
def root():
    return {
        "name": "AgriSat Fusion Intelligence Platform API",
        "docs": "/docs",
        "health": "/api/health",
    }
