"""Tests verifying SSL truststore setup, SSRF-guarded imagery proxy, country mapping,
1-degree grid bounds, and rule-based crop recommendations."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.core.ssl_setup import get_ssl_diagnostics
from backend.app.main import app
from backend.app.satellite.client import ALLOWED_IMAGERY_HOSTS, build_imagery_layers, fetch_imagery_bytes
from backend.app.services.recommendation_service import _classify_usda_texture, _range_score
from src.dataset_quality import analyze_split


def test_ssl_diagnostics_strict_tls():
    diag = get_ssl_diagnostics()
    assert diag["verify_disabled"] is False
    assert "certifi_bundle" in diag
    assert diag["truststore_active"] is True


def test_imagery_layers_and_ssrf_guard():
    # Strict asset verification: empty assets must return NO fake imagery URLs
    empty_layers = build_imagery_layers(
        "planetary_computer", "sentinel-2-l2a", "ITEM_EMPTY", "S2", {}
    )
    assert empty_layers == {}

    s2_assets = {"B02": {}, "B03": {}, "B04": {}, "B08": {}, "visual": {}}
    layers = build_imagery_layers(
        "planetary_computer", "sentinel-2-l2a", "ITEM_123", "S2", s2_assets
    )
    assert set(layers.keys()) == {"true_color", "false_color", "ndvi"}
    assert layers["ndvi"].startswith("/api/satellite/imagery?url=")

    s1_assets = {"vv": {}, "vh": {}}
    s1_layers = build_imagery_layers(
        "planetary_computer", "sentinel-1-rtc", "ITEM_S1", "S1", s1_assets
    )
    assert set(s1_layers.keys()) == {"vv", "vh", "vh_vv_ratio"}

    with pytest.raises(ValueError, match="Blocked imagery host"):
        fetch_imagery_bytes("https://evil.example.com/image.png")
    with pytest.raises(ValueError, match="Blocked imagery host"):
        fetch_imagery_bytes("http://planetarycomputer.microsoft.com/image.png")
    assert "planetarycomputer.microsoft.com" in ALLOWED_IMAGERY_HOSTS


def test_country_mapping_and_grid_rectangles():
    q = analyze_split(Path("data/splits/optimized_spatial_seed42_cell1.csv"), include_distances=False)
    assert q["crs"] == "EPSG:4326 (WGS 84)"
    assert q["total_samples"] == 29749
    assert q["shared_cells"] == 0
    assert len(q["country_distribution"]) >= 10
    total_country_samples = sum(c["total"] for c in q["country_distribution"])
    assert total_country_samples == 29749
    # Every spatial cell has valid 1°x1° bounding box
    for cell in q["spatial_cells"]:
        b = cell["bounds"]
        assert len(b) == 2 and len(b[0]) == 2 and len(b[1]) == 2
        assert b[0][0] < b[1][0] and b[0][1] < b[1][1]
        assert cell["country_region"]


def test_recommendation_scoring_helpers():
    assert _classify_usda_texture(45, 25, 30) == "clay"
    assert _classify_usda_texture(10, 75, 15) == "loamy sand"
    assert _classify_usda_texture(20, 40, 40) == "loam"
    assert _range_score(25, (20, 30), (10, 40)) == 1.0
    assert _range_score(5, (20, 30), (10, 40)) == 0.0
    assert 0.0 < _range_score(15, (20, 30), (10, 40)) < 1.0


def test_invalid_satellite_search_status():
    with TestClient(app) as client:
        r = client.post("/api/satellite/search", json={
            "lat": 12.97, "lon": 77.59,
            "start_date": "2025-12-31", "end_date": "2025-01-01",
            "provider": "planetary_computer",
        })
        assert r.status_code == 200
        assert r.json()["status"] == "INVALID_QUERY"
        # SSRF guard over HTTP
        bad_img = client.get("/api/satellite/imagery", params={"url": "https://evil.example.com/a.png"})
        assert bad_img.status_code == 400
        # CSV template download
        tmpl = client.get("/api/inference/template.csv")
        assert tmpl.status_code == 200 and "VV,VH,B2" in tmpl.text
        # Crop economics deterministic calculation using official published MSP
        msp = client.get("/api/economics/msp-reference")
        assert msp.status_code == 200 and msp.json()["is_live_mandi_price"] is False
        econ = client.post("/api/economics/calculate", json={
            "crop": "Paddy (Common)",
            "region": "Karnataka",
            "area_acres": 2.0,
            "seed_cost": 1500,
            "fertilizer_cost": 4000,
            "irrigation_cost": 2000,
            "labour_cost": 8000,
            "pesticide_cost": 1500,
            "machinery_cost": 3000,
            "other_cost": 1000,
            "expected_yield_qtl_per_acre": 20,
            "save_record": False,
        })
        assert econ.status_code == 200
        data = econ.json()
        assert data["total_cultivation_cost_inr"] == 42000.0
        assert data["estimated_gross_revenue_inr"] == 92000.0  # 40 qtl * 2300 MSP
        assert data["estimated_net_return_inr"] == 50000.0


def test_shared_aoi_persistence_roundtrip():
    with TestClient(app) as client:
        # Clear first
        assert client.delete("/api/aoi").status_code == 200
        assert client.get("/api/aoi").json()["has_aoi"] is False
        # Save exact user-selected AOI
        put = client.put("/api/aoi", json={
            "lat": 15.3647,
            "lon": 75.124,
            "field_name": "Hubballi Test Field",
            "location_source": "satellite_explorer",
            "area_ha": 12.5,
        })
        assert put.status_code == 200
        got = client.get("/api/aoi").json()
        assert got["has_aoi"] is True
        assert got["aoi"]["lat"] == 15.3647
        assert got["aoi"]["lon"] == 75.124
        assert got["aoi"]["field_name"] == "Hubballi Test Field"
        assert got["aoi"]["area_ha"] == 12.5
        # Clean up test row
        client.delete("/api/aoi")


def test_build_cache_eligibility_field_present():
    with TestClient(app) as client:
        ov = client.get("/api/datasets/overview")
        assert ov.status_code == 200
        elig = ov.json()["build_cache_eligibility"]
        assert isinstance(elig["eligible"], bool)
        assert isinstance(elig["reasons"], list)
        assert "h5py_installed" in elig
