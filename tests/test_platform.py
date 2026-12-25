"""Comprehensive unit & integration tests for extended models, data pipeline,
download safety, satellite parsing, training loop, and FastAPI backend."""

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.satellite.client import _compute_temporal_coverage, compute_bbox
from backend.app.satellite.features import parse_uploaded_features
from src.data import (
    apply_mask,
    compute_mask_stats,
    list_scenarios,
    make_scenario_masks,
    normalize,
)
from src.dataset_quality import analyze_split
from src.download_data import safe_extract_tar
from src.models import build_model, build_model_from_meta, predict_with_confidence
from src.train import train_model


def test_ma_v2_forward_and_all_missing_finite():
    model = build_model("ma_v2", n_classes=10, d=32).eval()
    x = torch.randn(4, 12, 13)
    m_full = torch.ones(4, 12, 2, dtype=torch.bool)
    m_zero = torch.zeros(4, 12, 2, dtype=torch.bool)
    m_no_s2 = m_full.clone()
    m_no_s2[:, :, 1] = False

    out_full = model(x, m_full)
    out_zero = model(torch.zeros_like(x), m_zero)
    out_nos2 = model(apply_mask(x, m_no_s2), m_no_s2)

    assert out_full.shape == (4, 10)
    assert torch.isfinite(out_full).all()
    assert torch.isfinite(out_zero).all()
    assert torch.isfinite(out_nos2).all()
    assert not torch.allclose(out_full, out_nos2)

    conf = predict_with_confidence(model, x, m_full)
    assert conf["probs"].shape == (4, 10)
    assert torch.allclose(conf["probs"].sum(dim=1), torch.ones(4), atol=1e-4)
    assert (conf["uncertainty"] >= 0).all() and (conf["uncertainty"] <= 1.001).all()
    assert "temporal_weights" in conf["details"]


def test_all_frozen_checkpoints_strict_load():
    ckpt_dir = Path("checkpoints")
    expected = [
        ("s2only_seed42", "s2only", 64, 102282),
        ("concat_seed42", "concat", 64, 102410),
        ("concat_nomoddrop_seed42", "concat", 64, 102410),
        ("concat_d76_seed42", "concat", 76, 143498),
        ("ma_seed42", "ma", 64, 144906),
        ("ma_nomoddrop_seed42", "ma", 64, 144906),
    ]
    x = torch.randn(2, 12, 13)
    m = torch.ones(2, 12, 2, dtype=torch.bool)
    for stem, arch, d, expected_params in expected:
        pt = ckpt_dir / f"{stem}.pt"
        meta = json.loads((ckpt_dir / f"{stem}.json").read_text(encoding="utf-8"))
        sd = torch.load(pt, map_location="cpu", weights_only=True)
        model = build_model_from_meta(arch, meta=meta, state_dict=sd)
        model.load_state_dict(sd, strict=True)
        model.eval()
        assert sum(p.numel() for p in model.parameters()) == expected_params
        out = model(x, m)
        assert out.shape == (2, 10) and torch.isfinite(out).all()


def test_apply_mask_supports_torch_tensors():
    x = torch.ones(2, 12, 13)
    m = torch.ones(2, 12, 2, dtype=torch.bool)
    m[0, :, 0] = False
    m[1, 2:5, 1] = False
    out = apply_mask(x, m)
    assert isinstance(out, torch.Tensor)
    assert (out[0, :, 0:2] == 0).all()
    assert (out[0, :, 2:13] == 1).all()
    assert (out[1, 2:5, 2:13] == 0).all()


def test_extended_scenarios_and_stats():
    scenarios = list_scenarios()
    assert len(scenarios) >= 12
    for scen in ("complete", "random_0.1", "random_0.3", "random_0.5", "random_0.7",
                 "block_0.5", "s2_gap_4", "s2_gap_6", "no_s1_0.0", "no_s2_0.0",
                 "partial_s1_0.5", "partial_s2_0.5", "periodic", "dual_burst_3"):
        masks = make_scenario_masks(5, scen, seed=42)
        assert masks.shape == (5, 12, 2)
        stats = compute_mask_stats(masks)
        assert 0.0 <= stats["s1_observed_pct"] <= 100.0
        assert 0.0 <= stats["s2_observed_pct"] <= 100.0

    # Custom mask validation
    custom = np.ones((12, 2), dtype=bool)
    custom[0:4, 0] = False
    cm = make_scenario_masks(2, "custom", seed=0, custom_mask=custom)
    assert not cm[:, 0:4, 0].any()


def test_safe_extract_blocks_path_traversal(tmp_path):
    bad_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tar:
        data = b"malicious"
        info = tarfile.TarInfo(name="../escape.txt")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="Unsafe archive entry blocked"):
        safe_extract_tar(bad_tar, tmp_path / "out")


def test_parse_uploaded_features_csv_and_nan():
    rows = [[float(i + j * 0.01) for j in range(13)] for i in range(12)]
    rows[3][4] = float("nan")  # missing optical observation at step 3
    csv_text = "VV,VH,B2,B3,B4,B5,B6,B7,B8,B8A,B9,B11,B12\n" + "\n".join(
        ",".join(str(v) for v in r) for r in rows
    )
    arr, mask, meta = parse_uploaded_features("sample.csv", csv_text.encode("utf-8"))
    assert arr.shape == (12, 13)
    assert np.isfinite(arr).all()
    assert mask is not None and mask.shape == (12, 2)
    assert not mask[3, 1]  # S2 step 3 marked missing
    assert mask[3, 0]      # S1 step 3 still observed
    assert meta.get("nonfinite_converted_to_missing") is True


def test_satellite_bbox_and_temporal_coverage():
    bb = compute_bbox(12.97, 77.59, 0.05)
    assert len(bb) == 4 and bb[0] < bb[2] and bb[1] < bb[3]
    items = [
        {"sensor": "S1", "acquired_at": "2025-01-15T00:00:00Z", "cloud_cover_pct": None},
        {"sensor": "S2", "acquired_at": "2025-01-20T00:00:00Z", "cloud_cover_pct": 12.5},
        {"sensor": "S2", "acquired_at": "2025-06-10T00:00:00Z", "cloud_cover_pct": 45.0},
    ]
    cov = _compute_temporal_coverage(items, "2025-01-01", "2025-12-31")
    assert cov["s1_bins_available"] == 1
    assert cov["s2_bins_available"] == 2
    assert len(cov["mask_12x2"]) == 12


def test_training_loop_synthetic_fixture_unit(tmp_path):
    """Unit-test the full training loop end-to-end on a tiny synthetic fixture (never used for real training)."""
    rng = np.random.default_rng(7)
    n = 60
    X = rng.normal(size=(n, 12, 13)).astype(np.float32)
    y = rng.integers(0, 3, size=n).astype(np.int64)
    split = np.array(["train"] * 36 + ["val"] * 12 + ["test"] * 12)
    mean = X[:36].mean(axis=(0, 1))
    std = np.maximum(X[:36].std(axis=(0, 1)), 1e-3)
    fixture = {
        "X": X,
        "y": y,
        "split": split,
        "classes": np.array(["c0", "c1", "c2"]),
        "mean": mean,
        "std": std,
    }
    res = train_model(
        model_name="ma_v2",
        out_dir=str(tmp_path),
        experiment_id="unit_ma_v2_test",
        seed=0,
        d=16,
        epochs=2,
        batch_size=12,
        patience=5,
        device_preference="cpu",
        dataset_override=fixture,
    )
    assert res["status"] == "completed"
    assert len(res["history"]) == 2
    assert Path(res["checkpoint_path"]).is_file()
    assert "random_0.0" in res["val"] and "no_s2_0.0" in res["val"]


def test_dataset_quality_real_split():
    q = analyze_split(Path("data/splits/optimized_spatial_seed42_cell1.csv"), include_distances=False)
    assert q["total_samples"] == 29749
    assert q["n_classes"] == 10
    assert q["n_cells"] == 174
    assert q["shared_cells"] == 0
    assert q["leakage_free_cells"] is True


def test_fastapi_endpoints_integration():
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/analytics/overview").json()["dataset_summary"]["total_samples"] == 29749
        assert len(client.get("/api/models/architectures").json()["architectures"]) == 4
        assert client.get("/api/models/checkpoints").status_code == 200
        assert client.get("/api/datasets/quality").json()["shared_cells"] == 0
        assert client.get("/api/missingness/scenarios").status_code == 200
        sim = client.post("/api/missingness/simulate", json={"scenario": "no_s2_0.0", "seed": 42})
        assert sim.status_code == 200 and sim.json()["stats"]["s2_observed_pct"] == 0.0
        assert client.get("/api/evaluation/summary").status_code == 200
        assert client.get("/api/analytics/insights").status_code == 200
        assert client.get("/api/experiments").status_code == 200
        # Real inference with zeroed (12, 13) tensor across frozen checkpoints
        pred = client.post("/api/inference/predict", json={
            "features": np.zeros((12, 13)).tolist(),
            "scenario": "block_0.5",
            "normalize_input": False,
        })
        assert pred.status_code == 200
        assert len(pred.json()["predictions"]) >= 3
        for p in pred.json()["predictions"]:
            assert 0.0 <= p["confidence"] <= 1.0
            assert np.isfinite(p["uncertainty_entropy"])
