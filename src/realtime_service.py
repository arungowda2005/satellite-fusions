"""Streaming / real-time inference service for satellite-fusions.

Loads frozen seed-42 checkpoints once at startup:
  - S2OnlyTransformer (s2only_seed42.pt)
  - ConcatTransformer (concat_seed42.pt)
  - MissingAwareFusion / MA (ma_seed42.pt)

Exposes poll_once() and a stream() generator returning per-model predictions,
confidences, availability mask summaries, provenance, and latency (ms).
All outputs are explicitly labeled unverified outside the frozen split-v1 test set.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any, Iterator, Mapping, Optional

import numpy as np
import torch

from src.data import load_cache
from src.models import build_model
from src.realtime_ingest import (
    AOISpec,
    CacheValReplayProvider,
    DEFAULT_CACHE_PATH,
    DEFAULT_CLASSES,
    IngestedSample,
    LiveAPIProvider,
    ObservationProvider,
    ReplayFileWatchProvider,
    VERIFICATION_STATUS,
)

logger = logging.getLogger(__name__)

DEFAULT_CKPT_DIR = Path("checkpoints")
DEFAULT_SPECS: dict[str, tuple[str, str]] = {
    "S2-only": ("s2only_seed42", "s2only"),
    "Concat": ("concat_seed42", "concat"),
    "MA": ("ma_seed42", "ma"),
}

LIVE_DISCLAIMER = "Live (Out-of-Freeze) — unverified outside the frozen split-v1 test set"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclass
class InferenceResult:
    """Structured multi-model prediction output for a single ingested sample."""

    sample_id: str
    predictions: dict[str, dict[str, Any]]
    total_latency_ms: float
    mask_summary: dict[str, Any]
    aoi: dict[str, Any]
    date_window: dict[str, str]
    provenance: dict[str, Any]
    inferred_at_utc: str
    verification_label: str = LIVE_DISCLAIMER
    verification_status: str = VERIFICATION_STATUS

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "verification_label": self.verification_label,
            "verification_status": self.verification_status,
            "inferred_at_utc": self.inferred_at_utc,
            "total_latency_ms": self.total_latency_ms,
            "aoi": self.aoi,
            "date_window": self.date_window,
            "mask_summary": self.mask_summary,
            "predictions": self.predictions,
            "provenance": self.provenance,
        }

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def _extract_model_kwargs(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Safely extract constructor kwargs (such as d) from checkpoint JSON metadata."""
    kwargs: dict[str, Any] = {}
    args = meta.get("args") if isinstance(meta.get("args"), Mapping) else {}
    cfg = meta.get("model_config") or meta.get("config") or {}
    if isinstance(cfg, Mapping):
        for key in ("n_classes", "d", "layers", "heads", "dropout"):
            if key in cfg and cfg[key] is not None:
                kwargs[key] = cfg[key]
    if "d" not in kwargs and "d" in args and args["d"] is not None:
        kwargs["d"] = int(args["d"])
    return kwargs


def _load_classes(cache_path: Path | str) -> list[str]:
    p = Path(cache_path)
    if p.is_file():
        try:
            cache = load_cache(str(p))
            if "classes" in cache and cache["classes"] is not None:
                return [str(c) for c in cache["classes"]]
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.warning("Could not load class names from %s (%s); using defaults.", p, exc)
    return list(DEFAULT_CLASSES)


def _load_models(
    ckpt_dir: Path | str,
    specs: Mapping[str, tuple[str, str]],
    device: str,
) -> dict[str, torch.nn.Module]:
    loaded: dict[str, torch.nn.Module] = {}
    base = Path(ckpt_dir)

    for label, (stem, arch) in specs.items():
        pt_path = base / f"{stem}.pt"
        json_path = base / f"{stem}.json"
        if not pt_path.is_file():
            logger.warning("Skipping %s: checkpoint not found at %s", label, pt_path)
            continue

        meta = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else {}
        kwargs = _extract_model_kwargs(meta)
        try:
            model = build_model(arch, **kwargs) if kwargs else build_model(arch)
        except TypeError:
            model = build_model(arch)

        try:
            state = torch.load(pt_path, map_location=device, weights_only=True)
        except TypeError:
            state = torch.load(pt_path, map_location=device)

        if isinstance(state, dict):
            for key in ("model_state_dict", "state_dict", "model"):
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break

        model.load_state_dict(state, strict=True)
        model.to(device)
        model.eval()
        loaded[label] = model
        logger.info("Loaded model %s (%s) from %s", label, arch, pt_path)

    return loaded


def summarize_mask(mask: np.ndarray) -> dict[str, Any]:
    """Compute human- and UI-friendly summary statistics for a (12, 2) mask."""
    m = np.asarray(mask, dtype=bool)
    if m.shape != (12, 2):
        raise ValueError(f"Expected mask shape (12, 2), got {m.shape}")

    s1_obs = int(m[:, 0].sum())
    s2_obs = int(m[:, 1].sum())
    both_obs = int((m[:, 0] & m[:, 1]).sum())
    both_miss = int((~m[:, 0] & ~m[:, 1]).sum())

    return {
        "mask": m.astype(int).tolist(),
        "s1_observed": s1_obs,
        "s2_observed": s2_obs,
        "s1_missing": 12 - s1_obs,
        "s2_missing": 12 - s2_obs,
        "both_observed": both_obs,
        "both_missing": both_miss,
        "s1_availability_pct": round(100.0 * s1_obs / 12.0, 1),
        "s2_availability_pct": round(100.0 * s2_obs / 12.0, 1),
    }


class RealtimeInferenceService:
    """Loads models once at startup and serves single-shot or streaming predictions."""

    def __init__(
        self,
        ckpt_dir: Path | str = DEFAULT_CKPT_DIR,
        cache_path: Path | str = DEFAULT_CACHE_PATH,
        device: str = "cpu",
        specs: Optional[Mapping[str, tuple[str, str]]] = None,
        models: Optional[Mapping[str, torch.nn.Module]] = None,
        classes: Optional[list[str]] = None,
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.cache_path = Path(cache_path)
        self.device = device
        self.specs = dict(specs or DEFAULT_SPECS)
        self.classes = list(classes) if classes is not None else _load_classes(self.cache_path)
        self.models: dict[str, torch.nn.Module] = (
            dict(models) if models is not None else _load_models(self.ckpt_dir, self.specs, self.device)
        )
        if not self.models:
            raise RuntimeError(f"No models loaded from {self.ckpt_dir}.")

    def predict_sample(self, sample: IngestedSample) -> InferenceResult:
        """Run all loaded models on a single normalized & masked IngestedSample."""
        x_np = np.asarray(sample.normalized_features, dtype=np.float32)
        m_np = np.asarray(sample.mask, dtype=bool)

        if x_np.shape != (12, 13):
            raise ValueError(f"Expected normalized_features shape (12, 13), got {x_np.shape}")
        if m_np.shape != (12, 2):
            raise ValueError(f"Expected mask shape (12, 2), got {m_np.shape}")
        if not np.isfinite(x_np).all():
            raise ValueError("Input features contain NaN or infinity.")

        x_t = torch.from_numpy(np.ascontiguousarray(x_np)).unsqueeze(0).to(self.device)
        m_t = torch.from_numpy(np.ascontiguousarray(m_np)).unsqueeze(0).to(self.device)

        t_start = time.perf_counter()
        predictions: dict[str, dict[str, Any]] = {}

        with torch.no_grad():
            for label, model in self.models.items():
                m_start = time.perf_counter()
                logits = model(x_t, m_t)
                if not torch.isfinite(logits).all():
                    raise RuntimeError(f"Non-finite logits emitted by model '{label}'.")
                probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                latency_ms = (time.perf_counter() - m_start) * 1000.0

                order = np.argsort(probs)[::-1]
                top_idx = int(order[0])
                top3 = [
                    {
                        "class_id": int(i),
                        "label": self.classes[int(i)],
                        "probability": round(float(probs[int(i)]), 4),
                    }
                    for i in order[:3]
                ]
                predictions[label] = {
                    "prediction": self.classes[top_idx],
                    "class_id": top_idx,
                    "confidence": round(float(probs[top_idx]), 4),
                    "latency_ms": round(latency_ms, 2),
                    "top3": top3,
                    "probs": [round(float(p), 5) for p in probs],
                }

        total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        return InferenceResult(
            sample_id=sample.sample_id,
            predictions=predictions,
            total_latency_ms=total_latency_ms,
            mask_summary=summarize_mask(m_np),
            aoi=sample.aoi,
            date_window=sample.date_window,
            provenance=sample.provenance,
            inferred_at_utc=_utc_now_iso(),
        )

    def poll_once(
        self,
        provider: ObservationProvider,
        aoi: AOISpec,
        cloud_threshold: float = 0.4,
    ) -> InferenceResult:
        """Fetch one sample from provider and run inference across all loaded models."""
        sample = provider.fetch(aoi, cloud_threshold=cloud_threshold)
        return self.predict_sample(sample)

    def stream(
        self,
        provider: ObservationProvider,
        aoi: AOISpec,
        interval_s: float = 2.0,
        max_steps: Optional[int] = None,
        cloud_threshold: float = 0.4,
    ) -> Iterator[InferenceResult]:
        """Generator polling loop yielding InferenceResult records."""
        step = 0
        while max_steps is None or max_steps <= 0 or step < max_steps:
            yield self.poll_once(provider, aoi, cloud_threshold=cloud_threshold)
            step += 1
            if max_steps is not None and max_steps > 0 and step >= max_steps:
                break
            if interval_s > 0:
                time.sleep(interval_s)


def create_provider(
    mode: str,
    *,
    watch_path: Optional[Path | str] = None,
    cache_path: Path | str = DEFAULT_CACHE_PATH,
    scenario: str = "normal",
    seed: int = 42,
    stac_url: Optional[str] = None,
    feature_api_url: Optional[str] = None,
    strict: bool = False,
) -> ObservationProvider:
    """Factory creating a configured observation provider."""
    key = mode.strip().lower()
    if key == "live":
        return LiveAPIProvider(
            stac_url=stac_url,
            feature_api_url=feature_api_url,
            cache_path=cache_path,
            strict=strict,
        )
    if key in ("replay", "file", "watch"):
        if not watch_path:
            raise ValueError("watch_path is required for replay/file-watch provider.")
        return ReplayFileWatchProvider(path=watch_path, cache_path=cache_path)
    if key in ("cache", "cache_val", "cache_replay"):
        return CacheValReplayProvider(cache_path=cache_path, scenario=scenario, seed=seed)
    raise ValueError(f"Unknown provider mode: '{mode}'. Choose from: live, replay, cache.")
