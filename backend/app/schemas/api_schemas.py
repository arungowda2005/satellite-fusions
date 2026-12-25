"""Pydantic request and response schemas for FastAPI routes."""

from typing import Any, Optional
from pydantic import BaseModel, Field


class DownloadRequest(BaseModel):
    files: list[str] = Field(default_factory=lambda: ["labels.geojson", "features.tar.gz"])
    extract: bool = True
    force: bool = False


class BuildCacheRequest(BaseModel):
    split_file: str = "optimized_spatial_seed42_cell1.csv"
    output_name: str = "cache_v2_seed42_cell1.npz"
    allow_nan_zero_fill: bool = False
    overwrite: bool = False


class MissingnessSimRequest(BaseModel):
    scenario: str = "random_0.3"
    seed: int = 1234
    n_samples: int = Field(default=1, ge=1, le=5000)
    custom_mask: Optional[list[list[bool]]] = None


class TrainStartRequest(BaseModel):
    model: str = Field(..., pattern="^(s2only|concat|ma|ma_v2)$")
    d: int = Field(default=64, ge=16, le=256)
    seed: int = Field(default=42, ge=0, le=999999)
    epochs: int = Field(default=40, ge=1, le=200)
    batch_size: int = Field(default=256, ge=8, le=1024)
    optimizer: str = Field(default="adamw", pattern="^(adamw|adam|sgd)$")
    lr: float = Field(default=1e-3, gt=0.0, le=0.1)
    weight_decay: float = Field(default=1e-2, ge=0.0, le=1.0)
    max_rate: float = Field(default=0.5, ge=0.0, le=1.0)
    moddrop: float = Field(default=0.1, ge=0.0, le=0.5)
    block_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    patience: int = Field(default=8, ge=1, le=100)
    val_mask_seed: int = Field(default=1234, ge=0)
    variant: str = ""
    cache_name: str = "cache_seed42_cell1.npz"
    resume_checkpoint: Optional[str] = None
    device: str = Field(default="auto", pattern="^(auto|cpu|cuda)$")
    use_class_weights: bool = True


class EvaluateRequest(BaseModel):
    split: str = Field(default="val", pattern="^(val|test)$")
    allow_test: bool = False
    mask_seed: int = 1234
    model_ids: Optional[list[str]] = None
    scenarios: Optional[list[str]] = None
    n_boot: int = Field(default=500, ge=100, le=5000)


class SatelliteSearchRequest(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    buffer_deg: float = Field(default=0.05, gt=0.001, le=2.0)
    bbox: Optional[list[float]] = None  # [min_lon, min_lat, max_lon, max_lat]
    start_date: str = "2025-01-01"
    end_date: str = "2025-12-31"
    max_cloud_cover: float = Field(default=100.0, ge=0.0, le=100.0)
    sensors: list[str] = Field(default_factory=lambda: ["S1", "S2"])
    provider: str = Field(default="planetary_computer", pattern="^(earth_search|planetary_computer|cdse)$")
    limit: int = Field(default=40, ge=1, le=100)
    save_region: bool = False
    region_name: Optional[str] = None
    polygon_geojson: Optional[dict[str, Any]] = None
    area_ha: Optional[float] = None


class GeocodeQueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=200)


class ReverseGeocodeRequest(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)


class PredictFeatureRequest(BaseModel):
    features: Optional[list[list[float]]] = None  # (12, 13)
    val_sample_index: Optional[int] = Field(default=None, ge=0)
    mask: Optional[list[list[bool]]] = None  # (12, 2)
    scenario: str = "complete"
    mask_seed: int = 1234
    model_ids: Optional[list[str]] = None
    normalize_input: bool = True
    temperature: float = Field(default=1.0, gt=0.05, le=10.0)
    source_type: str = Field(default="feature_input", pattern="^(val_sample|uploaded_feature|satellite_observation|feature_input)$")
    metadata: dict[str, Any] = Field(default_factory=dict)
