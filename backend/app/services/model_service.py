"""Model registry, checkpoint discovery/caching, and real PyTorch inference service."""

import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from backend.app.core.config import (
    CHECKPOINTS_DIR,
    DEFAULT_CACHE_NPZ,
    DEFAULT_CLASSES,
    EXPERIMENTS_DIR,
)
from backend.app.core.logging import get_logger
from backend.app.database.db import SessionLocal
from backend.app.database.models import ClassificationPrediction, ModelArchitecture, ModelCheckpoint
from src.data import apply_mask, compute_mask_stats, load_cache, make_scenario_masks, normalize
from src.models import (
    build_model_from_meta,
    infer_hidden_dim,
    list_architectures,
    predict_with_confidence,
)

log = get_logger(__name__)

_MODEL_CACHE: dict[str, tuple[torch.nn.Module, dict]] = {}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_checkpoints() -> list[dict]:
    """Discover all real `.pt` checkpoints (frozen `checkpoints/` + versioned `experiments/`) and JSON-only baselines."""
    items = []

    def _scan_dir(directory: Path, is_frozen: bool):
        if not directory.is_dir():
            return
        for json_p in sorted(directory.rglob("*.json")):
            if json_p.name.endswith(".quality.json"):
                continue
            try:
                meta = json.loads(json_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "val" not in meta:
                continue
            args = meta.get("args", {})
            arch = args.get("model") or meta.get("model") or "unknown"
            pt_p = json_p.with_suffix(".pt")
            has_weights = pt_p.is_file()
            model_id = json_p.stem if is_frozen else f"{json_p.parent.name}__{json_p.stem}"
            items.append({
                "id": model_id,
                "name": json_p.stem,
                "arch": arch,
                "d": args.get("d") or infer_hidden_dim(arch, meta=meta),
                "seed": int(args.get("seed", 42)),
                "params": meta.get("params"),
                "best_epoch": meta.get("best_epoch"),
                "best_val_macro_f1": meta.get("best_val_macro_f1") or (meta.get("val", {}).get("random_0.3", {}) or {}).get("macro_f1"),
                "moddrop": args.get("moddrop"),
                "variant": args.get("variant", ""),
                "device_trained": meta.get("device"),
                "gpu_trained": meta.get("gpu"),
                "torch_version": meta.get("torch"),
                "has_weights": has_weights,
                "pt_path": str(pt_p) if has_weights else None,
                "meta_path": str(json_p),
                "is_frozen": is_frozen,
                "provenance_note": (
                    "Supplementary experiment: exact historical training log not recovered."
                    if "d76" in json_p.stem
                    else ("Validation-only baseline (no fitted .pt checkpoint saved)." if not has_weights else None)
                ),
                "val": meta.get("val", {}),
                "history": meta.get("history", []),
                "duration_s": meta.get("duration_s"),
                "confusion_matrix_random_0": meta.get("confusion_matrix_random_0"),
            })

    _scan_dir(CHECKPOINTS_DIR, is_frozen=True)
    _scan_dir(EXPERIMENTS_DIR, is_frozen=False)
    return items


def seed_models_registry():
    db = SessionLocal()
    try:
        for arch in list_architectures():
            if not db.get(ModelArchitecture, arch["id"]):
                db.add(ModelArchitecture(
                    id=arch["id"],
                    name=arch["name"],
                    role=arch["role"],
                    uses_s1=arch["uses_s1"],
                    uses_s2=arch["uses_s2"],
                    uses_mask=arch["uses_mask"],
                    default_d=arch["default_d"],
                    description=arch["description"],
                ))
        db.flush()

        for ck in discover_checkpoints():
            if not ck["has_weights"] or ck["arch"] not in {"s2only", "concat", "ma", "ma_v2"}:
                continue
            existing = db.get(ModelCheckpoint, ck["id"])
            if not existing:
                db.add(ModelCheckpoint(
                    id=ck["id"],
                    architecture_id=ck["arch"],
                    file_path=ck["pt_path"],
                    meta_path=ck["meta_path"],
                    sha256=_sha256(Path(ck["pt_path"])),
                    hidden_dim=int(ck["d"] or 64),
                    params_count=int(ck["params"] or 0),
                    seed=int(ck["seed"]),
                    is_frozen=bool(ck["is_frozen"]),
                    best_epoch=ck["best_epoch"],
                    best_val_macro_f1=ck["best_val_macro_f1"],
                    val_metrics_json=ck["val"],
                ))
        db.commit()
    finally:
        db.close()


def _load_model_cached(model_id: str) -> tuple[torch.nn.Module, dict]:
    if model_id in _MODEL_CACHE:
        return _MODEL_CACHE[model_id]
    ckpts = {c["id"]: c for c in discover_checkpoints() if c["has_weights"]}
    if model_id not in ckpts:
        raise FileNotFoundError(f"Checkpoint '{model_id}' not found.")
    info = ckpts[model_id]
    meta = json.loads(Path(info["meta_path"]).read_text(encoding="utf-8"))
    state = torch.load(info["pt_path"], map_location="cpu", weights_only=True)
    model = build_model_from_meta(info["arch"], meta=meta, state_dict=state)
    model.load_state_dict(state, strict=True)
    model.eval()
    _MODEL_CACHE[model_id] = (model, info)
    return model, info


def get_validation_samples_info(limit: int = 50) -> dict:
    """Return metadata for real validation samples if the processed cache is available locally."""
    if not DEFAULT_CACHE_NPZ.is_file():
        return {
            "cache_available": False,
            "cache_path": str(DEFAULT_CACHE_NPZ),
            "samples": [],
            "message": "Processed cache not downloaded yet. Upload a (12, 13) feature file or download CropHarvest in Dataset Management.",
        }
    z = load_cache(str(DEFAULT_CACHE_NPZ))
    classes = [str(c) for c in z["classes"]] if "classes" in z else DEFAULT_CLASSES
    val_idx = np.where(z["split"] == "val")[0]
    chosen = val_idx[:limit]
    samples = []
    for pos, k in enumerate(chosen):
        samples.append({
            "val_index": int(pos),
            "global_index": int(k),
            "true_class": classes[int(z["y"][k])],
            "fname": str(z["fname"][k]) if "fname" in z else f"sample_{k}",
            "lat": round(float(z["lat"][k]), 4) if "lat" in z else None,
            "lon": round(float(z["lon"][k]), 4) if "lon" in z else None,
            "dataset": str(z["dataset"][k]) if "dataset" in z else None,
        })
    return {
        "cache_available": True,
        "total_val_samples": int(len(val_idx)),
        "classes": classes,
        "samples": samples,
    }


def run_inference(
    features: Optional[list[list[float]]] = None,
    val_sample_index: Optional[int] = None,
    mask: Optional[list[list[bool]]] = None,
    scenario: str = "complete",
    mask_seed: int = 1234,
    model_ids: Optional[list[str]] = None,
    normalize_input: bool = True,
    temperature: float = 1.0,
    source_type: str = "feature_input",
    metadata: Optional[dict] = None,
) -> dict:
    """Run real PyTorch inference across selected checkpoints with proper normalization and masking."""
    classes = DEFAULT_CLASSES
    true_class = None
    sample_info = {}

    if val_sample_index is not None:
        if not DEFAULT_CACHE_NPZ.is_file():
            raise FileNotFoundError("Processed cache not available locally. Download CropHarvest first or upload feature data.")
        z = load_cache(str(DEFAULT_CACHE_NPZ))
        classes = [str(c) for c in z["classes"]] if "classes" in z else DEFAULT_CLASSES
        val_idx = np.where(z["split"] == "val")[0]
        if val_sample_index >= len(val_idx):
            raise IndexError(f"val_sample_index {val_sample_index} out of range (max {len(val_idx) - 1}).")
        k = int(val_idx[val_sample_index])
        raw_x = z["X"][k : k + 1].astype(np.float32)
        x_norm = normalize(raw_x, z["mean"], z["std"])
        true_class = classes[int(z["y"][k])]
        source_type = "val_sample"
        sample_info = {
            "val_sample_index": val_sample_index,
            "global_index": k,
            "fname": str(z["fname"][k]) if "fname" in z else None,
            "dataset": str(z["dataset"][k]) if "dataset" in z else None,
            "lat": round(float(z["lat"][k]), 4) if "lat" in z else None,
            "lon": round(float(z["lon"][k]), 4) if "lon" in z else None,
        }
    elif features is not None:
        arr = np.asarray(features, dtype=np.float32)
        if arr.shape != (12, 13):
            raise ValueError(f"Expected features shape (12, 13), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Input features contain NaN or Infinity.")
        raw_x = arr[None, :, :]
        if normalize_input and DEFAULT_CACHE_NPZ.is_file():
            z = load_cache(str(DEFAULT_CACHE_NPZ))
            x_norm = normalize(raw_x, z["mean"], z["std"])
            sample_info["normalized_with"] = DEFAULT_CACHE_NPZ.name
        else:
            x_norm = raw_x
            sample_info["normalized_with"] = "none (cache mean/std unavailable or disabled)"
    else:
        raise ValueError("Provide either `val_sample_index` or `features` of shape (12, 13).")

    # Build availability mask
    if mask is not None:
        mask_arr = np.asarray(mask, dtype=bool)
        if mask_arr.shape != (12, 2):
            raise ValueError(f"Expected mask shape (12, 2), got {mask_arr.shape}")
        mask_batch = mask_arr[None, :, :]
        scenario = "custom"
    else:
        mask_batch = make_scenario_masks(1, scenario, seed=mask_seed)

    mask_stats = compute_mask_stats(mask_batch)

    # STRICT FIX: always apply mask to normalized features BEFORE forwarding to any model!
    x_masked = apply_mask(x_norm, mask_batch)
    x_t = torch.from_numpy(x_masked)
    m_t = torch.from_numpy(mask_batch)

    available = [c["id"] for c in discover_checkpoints() if c["has_weights"]]
    target_ids = model_ids if model_ids else [
        mid for mid in ["s2only_seed42", "concat_seed42", "concat_d76_seed42", "ma_seed42"]
        if mid in available
    ]
    if not target_ids:
        target_ids = available[:4]

    predictions = []
    db = SessionLocal()
    try:
        for mid in target_ids:
            model, info = _load_model_cached(mid)
            out = predict_with_confidence(model, x_t, m_t, temperature=temperature)
            probs = out["probs"][0].tolist()
            pred_idx = int(out["pred"][0].item())
            conf = float(out["confidence"][0].item())
            ent = float(out["uncertainty"][0].item())
            prob_map = {classes[i]: round(float(probs[i]), 5) for i in range(len(classes))}

            details_out = None
            if out["details"] is not None:
                details_out = {
                    "temporal_weights": [round(float(v), 4) for v in out["details"]["temporal_weights"][0].tolist()],
                    "s1_reliability": [round(float(v), 4) for v in out["details"]["sensor_reliability"][0, :, 0].tolist()],
                    "s2_reliability": [round(float(v), 4) for v in out["details"]["sensor_reliability"][0, :, 1].tolist()],
                }

            rec = {
                "model_id": mid,
                "arch": info["arch"],
                "d": info["d"],
                "is_frozen": info["is_frozen"],
                "predicted_class": classes[pred_idx],
                "predicted_class_id": pred_idx,
                "confidence": round(conf, 5),
                "uncertainty_entropy": round(ent, 5),
                "correct": (classes[pred_idx] == true_class) if true_class is not None else None,
                "probabilities": prob_map,
                "top_3": sorted(
                    [{"class_name": k, "probability": v} for k, v in prob_map.items()],
                    key=lambda r: r["probability"],
                    reverse=True,
                )[:3],
                "attention_details": details_out,
            }
            predictions.append(rec)

            db.add(ClassificationPrediction(
                source_type=source_type,
                model_id=mid,
                predicted_class=classes[pred_idx],
                confidence=conf,
                uncertainty_entropy=ent,
                true_class=true_class,
                s1_available_pct=mask_stats["s1_observed_pct"],
                s2_available_pct=mask_stats["s2_observed_pct"],
                probabilities_json=prob_map,
                metadata_json={**(metadata or {}), **sample_info, "scenario": scenario},
            ))
        db.commit()
    finally:
        db.close()

    return {
        "source_type": source_type,
        "true_class": true_class,
        "sample_info": sample_info,
        "scenario": scenario,
        "mask": mask_batch[0].tolist(),
        "mask_stats": mask_stats,
        "classes": classes,
        "temperature": temperature,
        "predictions": predictions,
    }
