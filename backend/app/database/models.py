"""ORM models for datasets, satellite acquisitions, regions, jobs, models, experiments, evaluations, and predictions."""

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.db import Base


def _utcnow():
    return datetime.now(timezone.utc)


class DatasetRecord(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), unique=True, index=True)
    source: Mapped[str] = mapped_column(String(255))
    description: Mapped[str] = mapped_column(Text, default="")
    license: Mapped[str] = mapped_column(String(120), default="CC-BY-4.0 / Research")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"))
    version_tag: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    split_file: Mapped[str] = mapped_column(String(255))
    cache_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    n_samples: Mapped[int] = mapped_column(Integer, default=0)
    n_classes: Mapped[int] = mapped_column(Integer, default=10)
    is_frozen: Mapped[bool] = mapped_column(Boolean, default=False)
    stats_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class GeographicRegion(Base):
    __tablename__ = "geographic_regions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200))
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    bbox_json: Mapped[list] = mapped_column(JSON, default=list)
    polygon_geojson: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    area_ha: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(60), default="manual")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class SatelliteAcquisition(Base):
    __tablename__ = "satellite_acquisitions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    region_id: Mapped[int | None] = mapped_column(ForeignKey("geographic_regions.id", ondelete="SET NULL"), nullable=True)
    provider: Mapped[str] = mapped_column(String(80))
    collection: Mapped[str] = mapped_column(String(120))
    item_id: Mapped[str] = mapped_column(String(255), index=True)
    sensor: Mapped[str] = mapped_column(String(16), index=True)  # S1 | S2
    acquired_at: Mapped[str] = mapped_column(String(64))
    processed_at: Mapped[str | None] = mapped_column(String(64), nullable=True)
    cloud_cover_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    bbox_json: Mapped[list] = mapped_column(JSON, default=list)
    bands_json: Mapped[list] = mapped_column(JSON, default=list)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ProcessingJob(Base):
    __tablename__ = "processing_jobs"

    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    job_type: Mapped[str] = mapped_column(String(50), index=True)  # download | extract | build_cache | train | eval
    status: Mapped[str] = mapped_column(String(32), default="queued", index=True)
    progress_pct: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str] = mapped_column(Text, default="")
    payload_json: Mapped[dict] = mapped_column(JSON, default=dict)
    result_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class ModelArchitecture(Base):
    __tablename__ = "model_architectures"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    role: Mapped[str] = mapped_column(String(100))
    uses_s1: Mapped[bool] = mapped_column(Boolean, default=True)
    uses_s2: Mapped[bool] = mapped_column(Boolean, default=True)
    uses_mask: Mapped[bool] = mapped_column(Boolean, default=False)
    default_d: Mapped[int] = mapped_column(Integer, default=64)
    description: Mapped[str] = mapped_column(Text, default="")


class ModelCheckpoint(Base):
    __tablename__ = "model_checkpoints"

    id: Mapped[str] = mapped_column(String(120), primary_key=True)
    architecture_id: Mapped[str] = mapped_column(ForeignKey("model_architectures.id"))
    file_path: Mapped[str] = mapped_column(String(500))
    meta_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    hidden_dim: Mapped[int] = mapped_column(Integer, default=64)
    params_count: Mapped[int] = mapped_column(Integer, default=0)
    seed: Mapped[int] = mapped_column(Integer, default=42)
    is_frozen: Mapped[bool] = mapped_column(Boolean, default=False)
    best_epoch: Mapped[int | None] = mapped_column(Integer, nullable=True)
    best_val_macro_f1: Mapped[float | None] = mapped_column(Float, nullable=True)
    val_metrics_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class TrainingExperiment(Base):
    __tablename__ = "training_experiments"

    id: Mapped[str] = mapped_column(String(120), primary_key=True)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    architecture_id: Mapped[str] = mapped_column(String(64), index=True)
    dataset_version: Mapped[str] = mapped_column(String(120), default="cache_seed42_cell1")
    seed: Mapped[int] = mapped_column(Integer, default=42)
    status: Mapped[str] = mapped_column(String(32), default="queued", index=True)
    device: Mapped[str] = mapped_column(String(32), default="cpu")
    config_json: Mapped[dict] = mapped_column(JSON, default=dict)
    history_json: Mapped[list] = mapped_column(JSON, default=list)
    val_metrics_json: Mapped[dict] = mapped_column(JSON, default=dict)
    best_epoch: Mapped[int | None] = mapped_column(Integer, nullable=True)
    best_val_macro_f1: Mapped[float | None] = mapped_column(Float, nullable=True)
    duration_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    checkpoint_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    is_frozen: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class EvaluationResult(Base):
    __tablename__ = "evaluation_results"

    id: Mapped[str] = mapped_column(String(120), primary_key=True)
    split_name: Mapped[str] = mapped_column(String(32))
    mask_seed: Mapped[int] = mapped_column(Integer, default=1234)
    n_samples: Mapped[int] = mapped_column(Integer, default=0)
    is_frozen_reference: Mapped[bool] = mapped_column(Boolean, default=False)
    results_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ClassificationPrediction(Base):
    __tablename__ = "classification_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_type: Mapped[str] = mapped_column(String(40))  # val_sample | uploaded_feature | satellite_observation
    model_id: Mapped[str] = mapped_column(String(120), index=True)
    predicted_class: Mapped[str] = mapped_column(String(80))
    confidence: Mapped[float] = mapped_column(Float)
    uncertainty_entropy: Mapped[float] = mapped_column(Float)
    true_class: Mapped[str | None] = mapped_column(String(80), nullable=True)
    s1_available_pct: Mapped[float] = mapped_column(Float, default=100.0)
    s2_available_pct: Mapped[float] = mapped_column(Float, default=100.0)
    probabilities_json: Mapped[dict] = mapped_column(JSON, default=dict)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class RecommendationRecord(Base):
    __tablename__ = "recommendation_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    season: Mapped[str] = mapped_column(String(40), default="auto")
    water_availability: Mapped[str] = mapped_column(String(40), default="moderate")
    climate_json: Mapped[dict] = mapped_column(JSON, default=dict)
    soil_json: Mapped[dict] = mapped_column(JSON, default=dict)
    recommendations_json: Mapped[list] = mapped_column(JSON, default=list)
    warnings_json: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class EconomicAnalysisRecord(Base):
    __tablename__ = "economic_analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    crop: Mapped[str] = mapped_column(String(100))
    region: Mapped[str] = mapped_column(String(150), default="India")
    area_acres: Mapped[float] = mapped_column(Float, default=1.0)
    total_cost_inr: Mapped[float] = mapped_column(Float)
    gross_revenue_inr: Mapped[float] = mapped_column(Float)
    net_return_inr: Mapped[float] = mapped_column(Float)
    bc_ratio: Mapped[float] = mapped_column(Float)
    inputs_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ActiveAoi(Base):
    """Persisted shared Area of Interest (AOI) linking Satellite Explorer & Crop Recommendation."""
    __tablename__ = "active_aoi"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)  # singleton row id=1
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    bbox_json: Mapped[list] = mapped_column(JSON, default=list)
    polygon_geojson: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    area_ha: Mapped[float | None] = mapped_column(Float, nullable=True)
    crs: Mapped[str] = mapped_column(String(40), default="EPSG:4326")
    field_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    location_source: Mapped[str] = mapped_column(String(80), default="manual_map_click")
    selected_at: Mapped[str] = mapped_column(String(64))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)
