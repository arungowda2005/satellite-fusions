"""Real-time and replay ingestion adapter for satellite-fusions.

Produces monthly (12, 13) feature tensors and (12, 2) sensor availability masks
compatible with the frozen CropHarvest-based models:
  - Channels 0:2  -> Sentinel-1 SAR (VV, VH)
  - Channels 2:13 -> Sentinel-2 Optical (B2, B3, B4, B5, B6, B7, B8, B8A, B9, B11, B12)
  - Mask col 0    -> Sentinel-1 observed (True/1) vs outage/missing (False/0)
  - Mask col 1    -> Sentinel-2 observed (True/1) vs cloudy/missing (False/0)

All live/streaming inferences produced via this module are *unverified outside
the frozen split-v1 test set*. No credentials are hardcoded; live providers read
configuration exclusively from environment variables.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from src.data import apply_mask, load_cache, normalize

logger = logging.getLogger(__name__)

TIMESTEPS = 12
NUM_CHANNELS = 13

S1_BANDS: tuple[str, ...] = ("VV", "VH")
S2_BANDS: tuple[str, ...] = (
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8",
    "B8A",
    "B9",
    "B11",
    "B12",
)
BANDS: tuple[str, ...] = S1_BANDS + S2_BANDS

DEFAULT_CLASSES: tuple[str, ...] = (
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
)

DEFAULT_CACHE_PATH = Path("data/processed/cache_seed42_cell1.npz")
VERIFICATION_STATUS = "unverified_outside_split_v1"

# Reasonable default fallback stats (derived solely as last-resort guard if cache is missing).
# When cache_seed42_cell1.npz exists, training-only cache statistics are always preferred.
_IDENTITY_MEAN = np.zeros((NUM_CHANNELS,), dtype=np.float32)
_IDENTITY_STD = np.ones((NUM_CHANNELS,), dtype=np.float32)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def default_date_window(reference_date: Optional[date] = None) -> tuple[str, str]:
    """Return a default 12-month ISO date window ending on reference_date (or today)."""
    end = reference_date or datetime.now(timezone.utc).date()
    start = end - timedelta(days=364)
    return start.isoformat(), end.isoformat()


def _parse_iso_date(value: str | date | datetime) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if "T" in text:
        text = text.split("T", 1)[0]
    if text.endswith("Z"):
        text = text[:-1]
    return date.fromisoformat(text)


@dataclass(frozen=True)
class AOISpec:
    """Area of interest and date window for satellite observation ingestion."""

    name: str = "custom-aoi"
    bbox: Optional[tuple[float, float, float, float]] = None  # (min_lon, min_lat, max_lon, max_lat)
    lat: Optional[float] = None
    lon: Optional[float] = None
    start_date: str = ""
    end_date: str = ""

    def __post_init__(self) -> None:
        if not self.start_date or not self.end_date:
            s_def, e_def = default_date_window()
            object.__setattr__(self, "start_date", self.start_date or s_def)
            object.__setattr__(self, "end_date", self.end_date or e_def)

        start = _parse_iso_date(self.start_date)
        end = _parse_iso_date(self.end_date)
        if end < start:
            raise ValueError(f"end_date ({self.end_date}) cannot precede start_date ({self.start_date})")

        if self.bbox is not None:
            if len(self.bbox) != 4:
                raise ValueError("bbox must be (min_lon, min_lat, max_lon, max_lat)")
            min_lon, min_lat, max_lon, max_lat = (float(v) for v in self.bbox)
            if not (-180.0 <= min_lon <= 180.0 and -180.0 <= max_lon <= 180.0 and min_lon < max_lon):
                raise ValueError(f"Invalid longitude bounds in bbox: {self.bbox}")
            if not (-90.0 <= min_lat <= 90.0 and -90.0 <= max_lat <= 90.0 and min_lat < max_lat):
                raise ValueError(f"Invalid latitude bounds in bbox: {self.bbox}")
            object.__setattr__(self, "bbox", (min_lon, min_lat, max_lon, max_lat))
            if self.lat is None:
                object.__setattr__(self, "lat", round((min_lat + max_lat) / 2.0, 5))
            if self.lon is None:
                object.__setattr__(self, "lon", round((min_lon + max_lon) / 2.0, 5))
        elif self.lat is not None and self.lon is not None:
            lat_f, lon_f = float(self.lat), float(self.lon)
            if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
                raise ValueError(f"Invalid lat/lon coordinates: ({lat_f}, {lon_f})")
            half = 0.05
            object.__setattr__(self, "lat", lat_f)
            object.__setattr__(self, "lon", lon_f)
            object.__setattr__(
                self,
                "bbox",
                (
                    round(max(-180.0, lon_f - half), 5),
                    round(max(-90.0, lat_f - half), 5),
                    round(min(180.0, lon_f + half), 5),
                    round(min(90.0, lat_f + half), 5),
                ),
            )
        else:
            raise ValueError("Provide either bbox=(min_lon, min_lat, max_lon, max_lat) or lat and lon")

    @classmethod
    def from_center(
        cls,
        lat: float,
        lon: float,
        half_deg: float = 0.05,
        name: str = "custom-aoi",
        start_date: str = "",
        end_date: str = "",
    ) -> "AOISpec":
        bbox = (
            max(-180.0, float(lon) - half_deg),
            max(-90.0, float(lat) - half_deg),
            min(180.0, float(lon) + half_deg),
            min(90.0, float(lat) + half_deg),
        )
        return cls(
            name=name,
            bbox=bbox,
            lat=float(lat),
            lon=float(lon),
            start_date=start_date,
            end_date=end_date,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "lat": self.lat,
            "lon": self.lon,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "start_date": self.start_date,
            "end_date": self.end_date,
        }


@dataclass
class MonthlyObservation:
    """Single incoming Sentinel-1 and/or Sentinel-2 observation record."""

    month_index: Optional[int] = None
    timestamp: Optional[str] = None
    s1: Optional[Mapping[str, float] | Sequence[float]] = None
    s2: Optional[Mapping[str, float] | Sequence[float]] = None
    cloud_fraction: Optional[float] = None
    s1_available: Optional[bool] = None
    s2_available: Optional[bool] = None
    source: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NormalizationStats:
    """Feature normalization statistics and provenance."""

    mean: np.ndarray
    std: np.ndarray
    source: str  # "training_cache" or "per_scene_fallback"
    cache_path: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "cache_path": self.cache_path,
            "mean": [round(float(v), 5) for v in self.mean],
            "std": [round(float(v), 5) for v in self.std],
        }


@dataclass
class IngestedSample:
    """Normalized, masked (12, 13) feature tensor plus (12, 2) mask and provenance."""

    sample_id: str
    raw_features: np.ndarray  # (12, 13) float32
    normalized_features: np.ndarray  # (12, 13) float32 (normalized + masked)
    mask: np.ndarray  # (12, 2) bool
    aoi: dict[str, Any]
    date_window: dict[str, str]
    provenance: dict[str, Any]

    def to_summary_dict(self) -> dict[str, Any]:
        s1_obs = int(self.mask[:, 0].sum())
        s2_obs = int(self.mask[:, 1].sum())
        return {
            "sample_id": self.sample_id,
            "shape": list(self.normalized_features.shape),
            "mask_shape": list(self.mask.shape),
            "s1_observed": s1_obs,
            "s2_observed": s2_obs,
            "aoi": self.aoi,
            "date_window": self.date_window,
            "provenance": self.provenance,
        }


def load_training_norm_stats(cache_path: Path | str = DEFAULT_CACHE_PATH) -> NormalizationStats:
    """Load training-only normalization mean/std from the frozen cache."""
    path = Path(cache_path)
    if not path.is_file():
        raise FileNotFoundError(f"Training cache not found for normalization stats: {path}")
    cache = load_cache(str(path))
    if "mean" not in cache or "std" not in cache:
        raise ValueError(f"Cache {path} is missing 'mean' or 'std' arrays.")
    mean = np.asarray(cache["mean"], dtype=np.float32)
    std = np.asarray(cache["std"], dtype=np.float32)
    if mean.shape != (NUM_CHANNELS,) or std.shape != (NUM_CHANNELS,):
        raise ValueError(f"Expected norm stats shape (13,), got mean={mean.shape}, std={std.shape}")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError(f"Invalid normalization stats in {path}")
    return NormalizationStats(
        mean=mean,
        std=std,
        source="training_cache",
        cache_path=str(path),
    )


def resolve_normalization(
    raw_features: np.ndarray,
    mask: np.ndarray,
    cache_path: Path | str = DEFAULT_CACHE_PATH,
    norm_stats: Optional[NormalizationStats] = None,
) -> tuple[NormalizationStats, list[str]]:
    """Return training cache stats when available, else safe per-scene fallback stats."""
    warnings: list[str] = []
    if norm_stats is not None:
        return norm_stats, warnings

    try:
        stats = load_training_norm_stats(cache_path)
        logger.debug("Normalization source: training_cache (%s)", cache_path)
        return stats, warnings
    except (FileNotFoundError, ValueError, OSError) as exc:
        msg = (
            f"Training cache normalization unavailable ({exc}); "
            "using per_scene_fallback statistics (uncalibrated relative to training split)."
        )
        logger.warning(msg)
        warnings.append(msg)

    raw = np.asarray(raw_features, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    mean = _IDENTITY_MEAN.copy()
    std = _IDENTITY_STD.copy()

    for ch in range(NUM_CHANNELS):
        col_mask = m[:, 0] if ch < 2 else m[:, 1]
        obs = raw[col_mask, ch]
        obs = obs[np.isfinite(obs)]
        if obs.size >= 2:
            mu = float(obs.mean())
            sigma = float(obs.std())
            mean[ch] = mu
            std[ch] = sigma if sigma > 1e-6 else 1.0
        elif obs.size == 1:
            mean[ch] = float(obs[0])
            std[ch] = 1.0

    return (
        NormalizationStats(
            mean=mean,
            std=std,
            source="per_scene_fallback",
            cache_path=None,
        ),
        warnings,
    )


def normalize_and_mask(
    raw_features: np.ndarray,
    mask: np.ndarray,
    norm_stats: NormalizationStats,
) -> np.ndarray:
    """Validate shapes, normalize with stats, and zero out missing sensor steps."""
    raw = np.asarray(raw_features, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)

    if raw.shape != (TIMESTEPS, NUM_CHANNELS):
        raise ValueError(f"Expected raw_features shape {(TIMESTEPS, NUM_CHANNELS)}, got {raw.shape}")
    if m.shape != (TIMESTEPS, 2):
        raise ValueError(f"Expected mask shape {(TIMESTEPS, 2)}, got {m.shape}")

    sanitized = np.where(np.isfinite(raw), raw, 0.0).astype(np.float32)
    normed = normalize(sanitized[None, :, :], norm_stats.mean, norm_stats.std)
    masked = apply_mask(normed, m[None, :, :])
    return masked[0].astype(np.float32)


def _extract_bands(
    payload: Optional[Mapping[str, float] | Sequence[float]],
    band_names: tuple[str, ...],
) -> Optional[np.ndarray]:
    if payload is None:
        return None
    if isinstance(payload, Mapping):
        vals = []
        for name in band_names:
            val = payload.get(name)
            if val is None:
                val = payload.get(name.lower())
            if val is None:
                return None
            vals.append(float(val))
        arr = np.asarray(vals, dtype=np.float32)
    else:
        arr = np.asarray(payload, dtype=np.float32)
        if arr.shape != (len(band_names),):
            return None

    if not np.isfinite(arr).all():
        return None
    return arr


def _timestamp_to_month_bin(ts: str, start: date, end: date) -> Optional[int]:
    try:
        dt = _parse_iso_date(ts)
    except ValueError:
        return None
    if dt < start or dt > end:
        return None
    total_days = max(1, (end - start).days + 1)
    offset = (dt - start).days
    idx = int((offset / total_days) * TIMESTEPS)
    return min(TIMESTEPS - 1, max(0, idx))


def aggregate_observations(
    observations: Sequence[MonthlyObservation],
    aoi: AOISpec,
    cloud_threshold: float = 0.4,
    provider: str = "unknown",
    norm_stats: Optional[NormalizationStats] = None,
    cache_path: Path | str = DEFAULT_CACHE_PATH,
    sample_id: Optional[str] = None,
    fallback_used: bool = False,
    fallback_reason: Optional[str] = None,
    extra_warnings: Optional[Sequence[str]] = None,
) -> IngestedSample:
    """Resample/aggregate raw observations into the exact (12, 13) + (12, 2) schema."""
    if not 0.0 <= cloud_threshold <= 1.0:
        raise ValueError(f"cloud_threshold must be between 0.0 and 1.0, got {cloud_threshold}")

    start = _parse_iso_date(aoi.start_date)
    end = _parse_iso_date(aoi.end_date)

    s1_bins: list[list[np.ndarray]] = [[] for _ in range(TIMESTEPS)]
    s2_bins: list[list[np.ndarray]] = [[] for _ in range(TIMESTEPS)]
    cloud_bins: list[list[float]] = [[] for _ in range(TIMESTEPS)]
    s1_outage_flags: list[bool] = [False] * TIMESTEPS
    s2_outage_flags: list[bool] = [False] * TIMESTEPS
    s2_cloud_rejected: list[bool] = [False] * TIMESTEPS
    sources_seen: set[str] = set()
    warnings: list[str] = list(extra_warnings or [])

    for obs in observations:
        if obs.month_index is not None:
            idx = int(obs.month_index)
            if not (0 <= idx < TIMESTEPS):
                warnings.append(f"Skipped observation with out-of-range month_index={idx}")
                continue
        elif obs.timestamp is not None:
            idx = _timestamp_to_month_bin(obs.timestamp, start, end)
            if idx is None:
                continue
        else:
            warnings.append("Skipped observation missing both month_index and timestamp")
            continue

        if obs.source:
            sources_seen.add(obs.source)

        if obs.cloud_fraction is not None and np.isfinite(obs.cloud_fraction):
            cf = float(np.clip(obs.cloud_fraction, 0.0, 1.0))
            cloud_bins[idx].append(cf)
        else:
            cf = None

        # Sentinel-1 (VV, VH)
        if obs.s1_available is False:
            s1_outage_flags[idx] = True
        else:
            s1_arr = _extract_bands(obs.s1, S1_BANDS)
            if s1_arr is not None:
                if np.allclose(s1_arr, 0.0):
                    s1_outage_flags[idx] = True
                else:
                    s1_bins[idx].append(s1_arr)

        # Sentinel-2 (B2..B12)
        if obs.s2_available is False:
            s2_outage_flags[idx] = True
        elif cf is not None and cf > cloud_threshold:
            s2_cloud_rejected[idx] = True
        else:
            s2_arr = _extract_bands(obs.s2, S2_BANDS)
            if s2_arr is not None:
                if np.allclose(s2_arr, 0.0):
                    s2_outage_flags[idx] = True
                else:
                    s2_bins[idx].append(s2_arr)

    raw = np.zeros((TIMESTEPS, NUM_CHANNELS), dtype=np.float32)
    mask = np.zeros((TIMESTEPS, 2), dtype=bool)
    per_step_s1_status: list[str] = []
    per_step_s2_status: list[str] = []
    cloud_fractions: list[Optional[float]] = []

    for t in range(TIMESTEPS):
        if s1_bins[t]:
            raw[t, 0:2] = np.median(np.stack(s1_bins[t], axis=0), axis=0).astype(np.float32)
            mask[t, 0] = True
            per_step_s1_status.append("observed")
        elif s1_outage_flags[t]:
            per_step_s1_status.append("sar_outage")
        else:
            per_step_s1_status.append("missing")

        if cloud_bins[t]:
            cloud_fractions.append(round(float(np.min(cloud_bins[t])), 3))
        else:
            cloud_fractions.append(None)

        if s2_bins[t]:
            raw[t, 2:13] = np.median(np.stack(s2_bins[t], axis=0), axis=0).astype(np.float32)
            mask[t, 1] = True
            per_step_s2_status.append("observed")
        elif s2_cloud_rejected[t]:
            per_step_s2_status.append("cloud_masked")
        elif s2_outage_flags[t]:
            per_step_s2_status.append("optical_outage")
        else:
            per_step_s2_status.append("missing")

    resolved_stats, norm_warnings = resolve_normalization(
        raw, mask, cache_path=cache_path, norm_stats=norm_stats
    )
    warnings.extend(norm_warnings)

    normed = normalize_and_mask(raw, mask, resolved_stats)

    if int(mask[:, 0].sum()) == 0:
        warnings.append("All 12 Sentinel-1 steps are missing or masked (complete SAR outage).")
    if int(mask[:, 1].sum()) == 0:
        warnings.append("All 12 Sentinel-2 steps are missing or masked (complete optical outage).")

    sid = sample_id or f"{aoi.name}_{aoi.start_date}_{aoi.end_date}_{int(datetime.now(timezone.utc).timestamp())}"
    provenance = {
        "provider": provider,
        "observation_sources": sorted(sources_seen),
        "norm_source": resolved_stats.source,
        "norm_cache_path": resolved_stats.cache_path,
        "cloud_threshold": float(cloud_threshold),
        "per_step_s1_status": per_step_s1_status,
        "per_step_s2_status": per_step_s2_status,
        "cloud_fractions": cloud_fractions,
        "s1_obs_count": int(mask[:, 0].sum()),
        "s2_obs_count": int(mask[:, 1].sum()),
        "fallback_used": bool(fallback_used),
        "fallback_reason": fallback_reason,
        "ingested_at_utc": _utc_now_iso(),
        "verification_status": VERIFICATION_STATUS,
        "warnings": warnings,
    }

    return IngestedSample(
        sample_id=sid,
        raw_features=raw,
        normalized_features=normed,
        mask=mask,
        aoi=aoi.to_dict(),
        date_window={"start_date": aoi.start_date, "end_date": aoi.end_date},
        provenance=provenance,
    )


def _observations_from_record(record: Mapping[str, Any], default_source: str = "replay") -> tuple[str, AOISpec, list[MonthlyObservation]]:
    """Parse a JSON/NDJSON/GeoJSON record into (sample_id, AOISpec, observations)."""
    props = record.get("properties") if record.get("type") == "Feature" else record
    if not isinstance(props, Mapping):
        raise ValueError("Record properties must be a mapping.")

    sample_id = str(props.get("sample_id") or record.get("id") or f"tile_{int(datetime.now(timezone.utc).timestamp())}")

    # Resolve AOI / geometry
    aoi_raw = props.get("aoi") if isinstance(props.get("aoi"), Mapping) else {}
    start_date = str(props.get("start_date") or aoi_raw.get("start_date") or "")
    end_date = str(props.get("end_date") or aoi_raw.get("end_date") or "")
    bbox = props.get("bbox") or aoi_raw.get("bbox") or record.get("bbox")
    lat = props.get("lat") if props.get("lat") is not None else aoi_raw.get("lat")
    lon = props.get("lon") if props.get("lon") is not None else aoi_raw.get("lon")

    geom = record.get("geometry")
    if bbox is None and lat is None and isinstance(geom, Mapping):
        gtype = geom.get("type")
        coords = geom.get("coordinates")
        if gtype == "Point" and isinstance(coords, (list, tuple)) and len(coords) >= 2:
            lon, lat = float(coords[0]), float(coords[1])
        elif gtype == "Polygon" and isinstance(coords, (list, tuple)) and coords:
            ring = coords[0]
            lons = [float(p[0]) for p in ring]
            lats = [float(p[1]) for p in ring]
            bbox = (min(lons), min(lats), max(lons), max(lats))

    if bbox is not None:
        aoi = AOISpec(
            name=str(props.get("name") or aoi_raw.get("name") or sample_id),
            bbox=tuple(float(v) for v in bbox),  # type: ignore[arg-type]
            start_date=start_date,
            end_date=end_date,
        )
    elif lat is not None and lon is not None:
        aoi = AOISpec.from_center(
            lat=float(lat),
            lon=float(lon),
            name=str(props.get("name") or aoi_raw.get("name") or sample_id),
            start_date=start_date,
            end_date=end_date,
        )
    else:
        # Fallback placeholder AOI (0, 0) when replay payload omits spatial coordinates.
        aoi = AOISpec.from_center(
            lat=0.0,
            lon=0.0,
            name=str(props.get("name") or sample_id),
            start_date=start_date,
            end_date=end_date,
        )

    observations: list[MonthlyObservation] = []

    if isinstance(props.get("observations"), list):
        for item in props["observations"]:
            if not isinstance(item, Mapping):
                continue
            observations.append(
                MonthlyObservation(
                    month_index=item.get("month_index"),
                    timestamp=item.get("timestamp"),
                    s1=item.get("s1"),
                    s2=item.get("s2"),
                    cloud_fraction=item.get("cloud_fraction"),
                    s1_available=item.get("s1_available"),
                    s2_available=item.get("s2_available"),
                    source=str(item.get("source") or default_source),
                    metadata=dict(item.get("metadata") or {}),
                )
            )
    elif isinstance(props.get("features"), list):
        # Compact matrix format: 12 x 13 raw feature array + optional mask/cloud_fractions
        mat = np.asarray(props["features"], dtype=np.float32)
        if mat.shape != (TIMESTEPS, NUM_CHANNELS):
            raise ValueError(f"Compact 'features' must have shape (12, 13), got {mat.shape}")
        m_raw = props.get("mask")
        cfs = props.get("cloud_fractions") or [None] * TIMESTEPS
        for t in range(TIMESTEPS):
            s1_ok = bool(m_raw[t][0]) if m_raw is not None else True
            s2_ok = bool(m_raw[t][1]) if m_raw is not None else True
            observations.append(
                MonthlyObservation(
                    month_index=t,
                    s1=mat[t, 0:2].tolist(),
                    s2=mat[t, 2:13].tolist(),
                    cloud_fraction=cfs[t] if t < len(cfs) else None,
                    s1_available=s1_ok,
                    s2_available=s2_ok,
                    source=default_source,
                )
            )
    else:
        raise ValueError("Payload must contain either 'observations' list or (12, 13) 'features' matrix.")

    return sample_id, aoi, observations


def parse_payload_records(path: Path | str) -> list[dict[str, Any]]:
    """Load one or more tile records from .json, .ndjson/.jsonl, or .geojson."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Replay file not found: {p}")

    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []

    suffix = p.suffix.lower()
    if suffix in (".ndjson", ".jsonl"):
        records: list[dict[str, Any]] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {lineno} of {p}: {exc}") from exc
            if isinstance(obj, dict):
                records.append(obj)
        return records

    data = json.loads(text)
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        if data.get("type") == "FeatureCollection" and isinstance(data.get("features"), list):
            return [item for item in data["features"] if isinstance(item, dict)]
        return [data]
    raise ValueError(f"Unsupported JSON payload type in {p}: {type(data).__name__}")


class ObservationProvider(ABC):
    """Abstract provider interface for live or replay satellite observations."""

    name: str = "base"

    @abstractmethod
    def fetch(self, aoi: AOISpec, cloud_threshold: float = 0.4) -> IngestedSample:
        """Fetch and adapt observations into an IngestedSample."""


class LiveAPIProvider(ObservationProvider):
    """Live/streaming Sentinel-1/2 provider configured via environment variables.

    Environment variables (never hardcoded):
      - SATFUSION_STAC_URL: STAC API base URL (e.g. https://earth-search.aws.element84.com/v1)
      - SATFUSION_FEATURE_API_URL: Optional JSON endpoint returning monthly VV/VH & B2-B12 bands
      - SATFUSION_API_KEY: Optional Bearer token / API key
      - SATFUSION_CLIENT_ID / SATFUSION_CLIENT_SECRET: Optional OAuth client credentials
      - SATFUSION_REQUEST_TIMEOUT: HTTP timeout in seconds (default: 15)
      - SATFUSION_CLOUD_THRESHOLD: Default cloud fraction cutoff (default: 0.4)

    When credentials/endpoints are missing or an external API is unreachable or
    rate-limited (HTTP 429), the provider degrades gracefully and emits explicit
    provenance warnings rather than crashing or fabricating pixel values.
    """

    name = "live_api"

    def __init__(
        self,
        stac_url: Optional[str] = None,
        feature_api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_s: Optional[float] = None,
        cache_path: Path | str = DEFAULT_CACHE_PATH,
        norm_stats: Optional[NormalizationStats] = None,
        http_fetcher: Optional[Callable[[Request, float], bytes]] = None,
        strict: bool = False,
    ) -> None:
        self.stac_url = (stac_url if stac_url is not None else os.getenv("SATFUSION_STAC_URL", "")).rstrip("/")
        self.feature_api_url = (
            feature_api_url if feature_api_url is not None else os.getenv("SATFUSION_FEATURE_API_URL", "")
        ).rstrip("/")
        self.api_key = api_key if api_key is not None else os.getenv("SATFUSION_API_KEY", "")
        self.client_id = os.getenv("SATFUSION_CLIENT_ID", "")
        self.client_secret = os.getenv("SATFUSION_CLIENT_SECRET", "")
        env_timeout = os.getenv("SATFUSION_REQUEST_TIMEOUT", "15")
        self.timeout_s = float(timeout_s if timeout_s is not None else env_timeout)
        self.cache_path = Path(cache_path)
        self.norm_stats = norm_stats
        self._http_fetcher = http_fetcher or _default_http_fetcher
        self.strict = strict

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "satellite-fusions-realtime/1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _fetch_feature_api(self, aoi: AOISpec, cloud_threshold: float) -> list[MonthlyObservation]:
        body = json.dumps(
            {
                "aoi": aoi.to_dict(),
                "cloud_threshold": cloud_threshold,
                "bands": list(BANDS),
                "timesteps": TIMESTEPS,
            }
        ).encode("utf-8")
        req = Request(self.feature_api_url, data=body, headers=self._headers(), method="POST")
        raw_bytes = self._http_fetcher(req, self.timeout_s)
        payload = json.loads(raw_bytes.decode("utf-8"))
        _, _, observations = _observations_from_record(payload, default_source="feature_api")
        return observations

    def _fetch_stac_metadata(self, aoi: AOISpec, cloud_threshold: float) -> tuple[list[MonthlyObservation], list[str]]:
        """Query a STAC /search endpoint for S1/S2 scene availability and cloud metadata."""
        warnings: list[str] = []
        search_url = self.stac_url if self.stac_url.endswith("/search") else f"{self.stac_url}/search"
        body = json.dumps(
            {
                "bbox": list(aoi.bbox) if aoi.bbox else None,
                "datetime": f"{aoi.start_date}T00:00:00Z/{aoi.end_date}T23:59:59Z",
                "collections": ["sentinel-2-l2a", "sentinel-1-grd"],
                "limit": 100,
            }
        ).encode("utf-8")
        req = Request(search_url, data=body, headers=self._headers(), method="POST")
        raw_bytes = self._http_fetcher(req, self.timeout_s)
        payload = json.loads(raw_bytes.decode("utf-8"))
        features = payload.get("features", []) if isinstance(payload, Mapping) else []

        observations: list[MonthlyObservation] = []
        for feat in features:
            props = feat.get("properties") or {}
            col = str(feat.get("collection") or "").lower()
            dt_str = str(props.get("datetime") or "")
            if not dt_str:
                continue
            cloud_pct = props.get("eo:cloud_cover")
            cf = float(cloud_pct) / 100.0 if cloud_pct is not None else None
            if "sentinel-2" in col:
                observations.append(
                    MonthlyObservation(
                        timestamp=dt_str,
                        s2=None,
                        cloud_fraction=cf,
                        s2_available=(cf is None or cf <= cloud_threshold),
                        source="stac_s2_metadata",
                        metadata={"scene_id": feat.get("id")},
                    )
                )
            elif "sentinel-1" in col:
                observations.append(
                    MonthlyObservation(
                        timestamp=dt_str,
                        s1=None,
                        s1_available=True,
                        source="stac_s1_metadata",
                        metadata={"scene_id": feat.get("id")},
                    )
                )

        warnings.append(
            f"STAC search returned {len(features)} scene metadata records, "
            "but SATFUSION_FEATURE_API_URL is not configured to extract calibrated VV/VH + B2-B12 band arrays; "
            "band tensors remain masked (0) rather than fabricating reflectance values."
        )
        return observations, warnings

    def fetch(self, aoi: AOISpec, cloud_threshold: float = 0.4) -> IngestedSample:
        env_cf = os.getenv("SATFUSION_CLOUD_THRESHOLD")
        if env_cf is not None and cloud_threshold == 0.4:
            try:
                cloud_threshold = float(env_cf)
            except ValueError:
                pass

        if not self.feature_api_url and not self.stac_url:
            reason = (
                "No live satellite endpoint configured. Set SATFUSION_FEATURE_API_URL "
                "(calibrated monthly band extractor) and/or SATFUSION_STAC_URL (STAC catalog search), "
                "plus SATFUSION_API_KEY if required by your provider."
            )
            if self.strict:
                raise RuntimeError(reason)
            logger.warning("LiveAPIProvider fallback: %s", reason)
            return aggregate_observations(
                observations=[],
                aoi=aoi,
                cloud_threshold=cloud_threshold,
                provider=self.name,
                norm_stats=self.norm_stats,
                cache_path=self.cache_path,
                fallback_used=True,
                fallback_reason=reason,
                extra_warnings=[reason],
            )

        try:
            if self.feature_api_url:
                obs = self._fetch_feature_api(aoi, cloud_threshold)
                return aggregate_observations(
                    observations=obs,
                    aoi=aoi,
                    cloud_threshold=cloud_threshold,
                    provider="live_feature_api",
                    norm_stats=self.norm_stats,
                    cache_path=self.cache_path,
                )

            obs, stac_warnings = self._fetch_stac_metadata(aoi, cloud_threshold)
            return aggregate_observations(
                observations=obs,
                aoi=aoi,
                cloud_threshold=cloud_threshold,
                provider="live_stac_metadata",
                norm_stats=self.norm_stats,
                cache_path=self.cache_path,
                fallback_used=True,
                fallback_reason="missing_feature_extractor_url",
                extra_warnings=stac_warnings,
            )

        except HTTPError as exc:
            if exc.code == 429:
                reason = f"Live API rate-limited (HTTP 429): {exc.reason}. Back off or switch to replay mode."
            else:
                reason = f"Live API HTTP error {exc.code}: {exc.reason}"
            if self.strict:
                raise RuntimeError(reason) from exc
            logger.warning(reason)
            return aggregate_observations(
                observations=[],
                aoi=aoi,
                cloud_threshold=cloud_threshold,
                provider=self.name,
                norm_stats=self.norm_stats,
                cache_path=self.cache_path,
                fallback_used=True,
                fallback_reason=reason,
                extra_warnings=[reason],
            )
        except (URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
            reason = f"Live API feed unavailable ({type(exc).__name__}: {exc}). Emitting degraded all-missing mask."
            if self.strict:
                raise RuntimeError(reason) from exc
            logger.warning(reason)
            return aggregate_observations(
                observations=[],
                aoi=aoi,
                cloud_threshold=cloud_threshold,
                provider=self.name,
                norm_stats=self.norm_stats,
                cache_path=self.cache_path,
                fallback_used=True,
                fallback_reason=reason,
                extra_warnings=[reason],
            )


def _default_http_fetcher(req: Request, timeout_s: float) -> bytes:
    with urlopen(req, timeout=timeout_s) as resp:
        return resp.read()


class ReplayFileWatchProvider(ObservationProvider):
    """Replay / Webhook / File-Watch provider for .json, .ndjson, .jsonl, and .geojson files."""

    name = "replay_file_watch"

    def __init__(
        self,
        path: Path | str,
        loop: bool = True,
        cache_path: Path | str = DEFAULT_CACHE_PATH,
        norm_stats: Optional[NormalizationStats] = None,
    ) -> None:
        self.path = Path(path)
        self.loop = loop
        self.cache_path = Path(cache_path)
        self.norm_stats = norm_stats
        self._cursor = 0
        self._seen_files: set[Path] = set()

    def reset(self) -> None:
        self._cursor = 0
        self._seen_files.clear()

    def _collect_records(self) -> list[dict[str, Any]]:
        if self.path.is_file():
            return parse_payload_records(self.path)
        if self.path.is_dir():
            patterns = ("*.json", "*.ndjson", "*.jsonl", "*.geojson")
            files: list[Path] = []
            for pat in patterns:
                files.extend(sorted(self.path.glob(pat)))
            records: list[dict[str, Any]] = []
            for f in files:
                try:
                    records.extend(parse_payload_records(f))
                except (OSError, ValueError) as exc:
                    logger.warning("Skipping invalid replay file %s: %s", f, exc)
            return records
        return []

    def fetch(self, aoi: AOISpec, cloud_threshold: float = 0.4) -> IngestedSample:
        records = self._collect_records()
        if not records:
            reason = f"No replay records found at '{self.path}'."
            return aggregate_observations(
                observations=[],
                aoi=aoi,
                cloud_threshold=cloud_threshold,
                provider=self.name,
                norm_stats=self.norm_stats,
                cache_path=self.cache_path,
                fallback_used=True,
                fallback_reason=reason,
                extra_warnings=[reason],
            )

        if self._cursor >= len(records):
            if self.loop:
                self._cursor = 0
            else:
                self._cursor = len(records) - 1

        record = records[self._cursor]
        self._cursor += 1

        sample_id, rec_aoi, observations = _observations_from_record(record, default_source="replay_file")
        # If caller supplied a specific AOI name other than default, keep record coords unless empty.
        return aggregate_observations(
            observations=observations,
            aoi=rec_aoi,
            cloud_threshold=cloud_threshold,
            provider=self.name,
            norm_stats=self.norm_stats,
            cache_path=self.cache_path,
            sample_id=sample_id,
            extra_warnings=[
                "Replay/file-watch stream (local demo fixture; unverified outside frozen split-v1 test set)."
            ],
        )


class CacheValReplayProvider(ObservationProvider):
    """Offline demo stream that replays validation-split samples from cache_seed42_cell1.npz.

    Strictly restricted to split == 'val' (never touches locked 'test' split).
    """

    name = "cache_val_replay"

    def __init__(
        self,
        cache_path: Path | str = DEFAULT_CACHE_PATH,
        scenario: str = "normal",
        seed: int = 42,
        start_index: int = 0,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.scenario = scenario
        self.seed = int(seed)
        self._cursor = int(start_index)
        self._cache_loaded = False
        self._X_val: Optional[np.ndarray] = None
        self._y_val: Optional[np.ndarray] = None
        self._val_indices: Optional[np.ndarray] = None
        self._fnames: Optional[np.ndarray] = None
        self._classes: tuple[str, ...] = DEFAULT_CLASSES
        self._norm_stats: Optional[NormalizationStats] = None

    def _ensure_loaded(self) -> None:
        if self._cache_loaded:
            return
        data = load_cache(str(self.cache_path))
        val_idx = np.where(data["split"] == "val")[0]
        self._val_indices = val_idx
        self._X_val = np.asarray(data["X"][val_idx], dtype=np.float32)
        self._y_val = np.asarray(data["y"][val_idx], dtype=np.int64)
        self._fnames = data["fname"][val_idx] if "fname" in data else None
        if "classes" in data:
            self._classes = tuple(str(c) for c in data["classes"])
        self._norm_stats = NormalizationStats(
            mean=np.asarray(data["mean"], dtype=np.float32),
            std=np.asarray(data["std"], dtype=np.float32),
            source="training_cache",
            cache_path=str(self.cache_path),
        )
        self._cache_loaded = True

    def fetch(self, aoi: AOISpec, cloud_threshold: float = 0.4) -> IngestedSample:
        self._ensure_loaded()
        assert self._X_val is not None and self._y_val is not None and self._val_indices is not None

        pos = self._cursor % len(self._X_val)
        global_idx = int(self._val_indices[pos])
        raw_x = self._X_val[pos]
        true_class = self._classes[int(self._y_val[pos])]
        fname = str(self._fnames[pos]) if self._fnames is not None else f"val_{global_idx}"
        self._cursor += 1

        rng = np.random.default_rng(np.random.SeedSequence([self.seed, global_idx]))
        cloud_fracs: list[float] = []
        s1_flags: list[bool] = [True] * TIMESTEPS
        s2_flags: list[bool] = [True] * TIMESTEPS

        if self.scenario == "cloudy_block":
            start_m = int(rng.integers(0, TIMESTEPS - 5))
            for t in range(TIMESTEPS):
                if start_m <= t < start_m + 6:
                    cloud_fracs.append(round(float(rng.uniform(0.65, 0.98)), 2))
                else:
                    cloud_fracs.append(round(float(rng.uniform(0.0, 0.25)), 2))
        elif self.scenario == "sar_outage":
            for t in range(TIMESTEPS):
                cloud_fracs.append(round(float(rng.uniform(0.0, 0.30)), 2))
                if t in (3, 4, 5, 6):
                    s1_flags[t] = False
        elif self.scenario == "random_gaps":
            for t in range(TIMESTEPS):
                cloud_fracs.append(round(float(rng.uniform(0.0, 0.85)), 2))
                s1_flags[t] = bool(rng.random() >= 0.2)
        else:
            cloud_fracs = [round(float(rng.uniform(0.0, 0.25)), 2) for _ in range(TIMESTEPS)]

        observations = [
            MonthlyObservation(
                month_index=t,
                s1=raw_x[t, 0:2].tolist(),
                s2=raw_x[t, 2:13].tolist(),
                cloud_fraction=cloud_fracs[t],
                s1_available=s1_flags[t],
                s2_available=s2_flags[t],
                source="cache_val_split",
            )
            for t in range(TIMESTEPS)
        ]

        sample = aggregate_observations(
            observations=observations,
            aoi=aoi,
            cloud_threshold=cloud_threshold,
            provider=self.name,
            norm_stats=self._norm_stats,
            cache_path=self.cache_path,
            sample_id=f"val_{global_idx}",
            extra_warnings=[
                f"Offline replay from frozen validation split (sample {global_idx}, fname={fname}, label={true_class}, scenario={self.scenario}). "
                "Does not touch locked test split."
            ],
        )
        sample.provenance["replay_true_class"] = true_class
        sample.provenance["replay_sample_index"] = global_idx
        sample.provenance["replay_scenario"] = self.scenario
        return sample
