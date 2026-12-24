"""Unit tests for the real-time ingestion adapter and streaming inference service.

All tests run completely offline without network access or API credentials.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError, URLError

import numpy as np
import pytest
import torch

from src.models import build_model
from src.realtime_ingest import (
    AOISpec,
    BANDS,
    CacheValReplayProvider,
    LiveAPIProvider,
    MonthlyObservation,
    NormalizationStats,
    ReplayFileWatchProvider,
    S1_BANDS,
    S2_BANDS,
    VERIFICATION_STATUS,
    aggregate_observations,
)
from src.realtime_service import (
    LIVE_DISCLAIMER,
    RealtimeInferenceService,
    summarize_mask,
)


def _sample_obs(
    month_index: int,
    *,
    cloud_fraction: float = 0.1,
    s1_available: bool = True,
    s2_available: bool = True,
) -> MonthlyObservation:
    s1 = {b: -10.0 - 0.1 * i - 0.2 * month_index for i, b in enumerate(S1_BANDS)} if s1_available else None
    s2 = {b: 1500.0 + 10.0 * i + 5.0 * month_index for i, b in enumerate(S2_BANDS)} if s2_available else None
    return MonthlyObservation(
        month_index=month_index,
        s1=s1,
        s2=s2,
        cloud_fraction=cloud_fraction,
        s1_available=s1_available,
        s2_available=s2_available,
        source="unit_test",
    )


def _default_aoi() -> AOISpec:
    return AOISpec.from_center(
        lat=-21.0,
        lon=55.5,
        name="test-aoi",
        start_date="2026-01-01",
        end_date="2026-12-31",
    )


def _unit_norm_stats() -> NormalizationStats:
    return NormalizationStats(
        mean=np.zeros(len(BANDS), dtype=np.float32),
        std=np.ones(len(BANDS), dtype=np.float32),
        source="training_cache",
        cache_path="mock_cache.npz",
    )


def test_aggregate_schema_shape_and_provenance():
    obs = [_sample_obs(t, cloud_fraction=0.15) for t in range(12)]
    sample = aggregate_observations(
        obs,
        _default_aoi(),
        cloud_threshold=0.4,
        provider="unit_test",
        norm_stats=_unit_norm_stats(),
        sample_id="s1",
    )

    assert sample.raw_features.shape == (12, 13)
    assert sample.normalized_features.shape == (12, 13)
    assert sample.normalized_features.dtype == np.float32
    assert sample.mask.shape == (12, 2)
    assert sample.mask.dtype == bool
    assert sample.mask.all()
    assert np.isfinite(sample.normalized_features).all()
    assert sample.provenance["norm_source"] == "training_cache"
    assert sample.provenance["verification_status"] == VERIFICATION_STATUS
    assert sample.provenance["s1_obs_count"] == 12
    assert sample.provenance["s2_obs_count"] == 12


def test_cloud_masking_zeros_s2_and_preserves_s1():
    cloudy_months = {2, 3, 4}
    obs = [
        _sample_obs(t, cloud_fraction=0.85 if t in cloudy_months else 0.1)
        for t in range(12)
    ]
    sample = aggregate_observations(
        obs,
        _default_aoi(),
        cloud_threshold=0.4,
        norm_stats=_unit_norm_stats(),
    )

    # S1 stays observed across all 12 months
    assert sample.mask[:, 0].all()
    # Cloudy S2 steps are marked False (0) and zeroed in normalized tensor
    for t in range(12):
        if t in cloudy_months:
            assert not sample.mask[t, 1]
            assert np.all(sample.normalized_features[t, 2:13] == 0.0)
            assert sample.provenance["per_step_s2_status"][t] == "cloud_masked"
        else:
            assert sample.mask[t, 1]
            assert sample.provenance["per_step_s2_status"][t] == "observed"


def test_sar_outage_and_nonfinite_handling():
    obs = [_sample_obs(t, s1_available=(t not in {5, 6})) for t in range(12)]
    # Inject a non-finite S2 reading at month 9
    obs[9] = MonthlyObservation(
        month_index=9,
        s1={"VV": -11.0, "VH": -18.5},
        s2={"B2": float("nan"), **{b: 1500.0 for b in S2_BANDS[1:]}},
        cloud_fraction=0.05,
        source="unit_test",
    )

    sample = aggregate_observations(
        obs,
        _default_aoi(),
        norm_stats=_unit_norm_stats(),
    )

    assert not sample.mask[5, 0] and not sample.mask[6, 0]
    assert sample.provenance["per_step_s1_status"][5] == "sar_outage"
    assert np.all(sample.normalized_features[5:7, 0:2] == 0.0)
    assert not sample.mask[9, 1]
    assert np.isfinite(sample.normalized_features).all()


def test_timestamp_binning_and_median_aggregation():
    obs = [
        MonthlyObservation(
            timestamp="2026-01-10T00:00:00Z",
            s1=[-10.0, -18.0],
            s2=[1000.0] * 11,
            cloud_fraction=0.1,
            source="t1",
        ),
        MonthlyObservation(
            timestamp="2026-01-20T00:00:00Z",
            s1=[-12.0, -20.0],
            s2=[2000.0] * 11,
            cloud_fraction=0.2,
            source="t2",
        ),
        # Cloudy duplicate should be ignored while keeping clear scenes
        MonthlyObservation(
            timestamp="2026-01-25T00:00:00Z",
            s1=[-99.0, -99.0],
            s2=[9999.0] * 11,
            cloud_fraction=0.95,
            source="t3",
        ),
    ]
    sample = aggregate_observations(
        obs,
        _default_aoi(),
        cloud_threshold=0.4,
        norm_stats=_unit_norm_stats(),
    )

    assert sample.mask[0, 0] and sample.mask[0, 1]
    assert np.isclose(sample.raw_features[0, 2], 1500.0)
    # Cloud fraction records best (minimum) observed cloud fraction in bin
    assert sample.provenance["cloud_fractions"][0] == pytest.approx(0.1)


def test_per_scene_fallback_normalization_when_cache_missing(tmp_path: Path):
    obs = [_sample_obs(t) for t in range(12)]
    missing_cache = tmp_path / "does_not_exist.npz"

    sample = aggregate_observations(
        obs,
        _default_aoi(),
        cache_path=missing_cache,
    )

    assert sample.provenance["norm_source"] == "per_scene_fallback"
    assert sample.provenance["norm_cache_path"] is None
    assert any("per_scene_fallback" in w for w in sample.provenance["warnings"])
    assert np.isfinite(sample.normalized_features).all()


def test_live_api_provider_graceful_fallback_without_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv("SATFUSION_STAC_URL", raising=False)
    monkeypatch.delenv("SATFUSION_FEATURE_API_URL", raising=False)
    monkeypatch.delenv("SATFUSION_API_KEY", raising=False)

    provider = LiveAPIProvider(cache_path=tmp_path / "missing_cache.npz")
    sample = provider.fetch(_default_aoi())

    assert sample.raw_features.shape == (12, 13)
    assert sample.mask.shape == (12, 2)
    assert not sample.mask.any()
    assert sample.provenance["fallback_used"] is True
    assert "SATFUSION_FEATURE_API_URL" in (sample.provenance["fallback_reason"] or "")


def test_live_api_provider_handles_429_and_network_errors(tmp_path: Path):
    def rate_limit_fetcher(_req, _timeout):
        raise HTTPError(url="https://example.invalid", code=429, msg="Too Many Requests", hdrs=None, fp=None)

    p429 = LiveAPIProvider(
        feature_api_url="https://example.invalid/features",
        cache_path=tmp_path / "missing.npz",
        http_fetcher=rate_limit_fetcher,
    )
    res429 = p429.fetch(_default_aoi())
    assert res429.provenance["fallback_used"] is True
    assert "429" in (res429.provenance["fallback_reason"] or "")
    assert not res429.mask.any()

    def down_fetcher(_req, _timeout):
        raise URLError("DNS failure")

    p_down = LiveAPIProvider(
        feature_api_url="https://example.invalid/features",
        cache_path=tmp_path / "missing.npz",
        http_fetcher=down_fetcher,
    )
    res_down = p_down.fetch(_default_aoi())
    assert res_down.provenance["fallback_used"] is True
    assert "URLError" in (res_down.provenance["fallback_reason"] or "")
    assert np.isfinite(res_down.normalized_features).all()


def test_live_api_provider_stac_metadata_does_not_fabricate_bands(tmp_path: Path):
    fake_stac = {
        "type": "FeatureCollection",
        "features": [
            {
                "id": "S2A_DEMO",
                "collection": "sentinel-2-l2a",
                "properties": {"datetime": "2026-03-10T10:00:00Z", "eo:cloud_cover": 12.0},
            }
        ],
    }

    def stac_fetcher(_req, _timeout):
        return json.dumps(fake_stac).encode("utf-8")

    provider = LiveAPIProvider(
        stac_url="https://example.invalid/stac",
        cache_path=tmp_path / "missing.npz",
        http_fetcher=stac_fetcher,
    )
    sample = provider.fetch(_default_aoi())
    assert sample.provenance["fallback_used"] is True
    assert sample.provenance["provider"] == "live_stac_metadata"
    # No pixel extractor configured -> bands stay masked rather than fabricated
    assert not sample.mask.any()


def test_replay_file_watch_ndjson_and_geojson(tmp_path: Path):
    ndjson_file = tmp_path / "stream.ndjson"
    rec1 = {
        "type": "Feature",
        "id": "tile_a",
        "geometry": {"type": "Point", "coordinates": [55.5, -21.0]},
        "properties": {
            "start_date": "2026-01-01",
            "end_date": "2026-12-31",
            "observations": [
                {
                    "month_index": t,
                    "s1": [-10.5, -18.0],
                    "s2": [1500.0] * 11,
                    "cloud_fraction": 0.9 if t == 0 else 0.1,
                }
                for t in range(12)
            ],
        },
    }
    rec2 = {
        "sample_id": "tile_b",
        "lat": 12.9,
        "lon": 77.6,
        "start_date": "2026-01-01",
        "end_date": "2026-12-31",
        "features": np.full((12, 13), 10.0, dtype=np.float32).tolist(),
        "mask": [[1, 1] if t < 10 else [0, 1] for t in range(12)],
    }
    ndjson_file.write_text(json.dumps(rec1) + "\n" + json.dumps(rec2) + "\n", encoding="utf-8")

    provider = ReplayFileWatchProvider(path=tmp_path, norm_stats=_unit_norm_stats())
    s1 = provider.fetch(_default_aoi(), cloud_threshold=0.4)
    s2 = provider.fetch(_default_aoi(), cloud_threshold=0.4)

    assert s1.sample_id == "tile_a"
    assert not s1.mask[0, 1] and s1.mask[1, 1]
    assert s2.sample_id == "tile_b"
    assert s2.mask[:, 0].sum() == 10
    assert s2.mask[:, 1].sum() == 12


def test_realtime_service_stream_with_all_three_architectures():
    # Lightweight untrained models keep CI fast and checkpoint-independent.
    models = {
        "S2-only": build_model("s2only", n_classes=10, d=16, layers=1, heads=2).eval(),
        "Concat": build_model("concat", n_classes=10, d=16, layers=1, heads=2).eval(),
        "MA": build_model("ma", n_classes=10, d=16, layers=1, heads=2).eval(),
    }
    service = RealtimeInferenceService(models=models)

    # All-missing outage sample must still produce finite predictions for all models.
    sample = aggregate_observations(
        observations=[],
        aoi=_default_aoi(),
        norm_stats=_unit_norm_stats(),
        fallback_used=True,
        fallback_reason="simulated_total_outage",
    )
    res = service.predict_sample(sample)

    assert res.verification_label == LIVE_DISCLAIMER
    assert set(res.predictions.keys()) == {"S2-only", "Concat", "MA"}
    assert res.total_latency_ms >= 0.0
    assert res.mask_summary["s1_observed"] == 0
    assert res.mask_summary["s2_observed"] == 0
    for pred in res.predictions.values():
        assert 0.0 <= pred["confidence"] <= 1.0
        assert pred["latency_ms"] >= 0.0
        assert len(pred["top3"]) == 3


def test_summarize_mask_counts():
    m = np.ones((12, 2), dtype=bool)
    m[0:3, 0] = False
    m[2:5, 1] = False
    s = summarize_mask(m)
    assert s["s1_observed"] == 9
    assert s["s2_observed"] == 9
    assert s["both_missing"] == 1  # step 2
    assert s["s1_availability_pct"] == 75.0


@pytest.mark.skipif(
    not Path("data/processed/cache_seed42_cell1.npz").is_file(),
    reason="Processed cache not present in CI environment",
)
def test_cache_val_replay_provider_smoke():
    provider = CacheValReplayProvider(scenario="cloudy_block", seed=42)
    sample = provider.fetch(_default_aoi(), cloud_threshold=0.4)
    assert sample.normalized_features.shape == (12, 13)
    assert sample.mask.shape == (12, 2)
    assert sample.provenance["norm_source"] == "training_cache"
    assert sample.mask[:, 1].sum() < 12


def test_karnataka_replay_fixture_monsoon_and_sar_outage():
    fixture = Path("data/replay/karnataka_sample_stream.ndjson")
    assert fixture.is_file()
    provider = ReplayFileWatchProvider(path=fixture, loop=False, norm_stats=_unit_norm_stats())
    expected_ids = [
        ("karnataka_bengaluru_rural_kattigenahalli_synthetic", (77.55, 13.10, 77.70, 13.22), 4),
        ("karnataka_koppal_ag_belt_synthetic", (76.00, 15.20, 76.60, 15.80), 6),
        ("karnataka_raichur_synthetic", (77.20, 16.05, 77.55, 16.35), 5),
    ]
    for exp_id, exp_bbox, exp_gap_len in expected_ids:
        sample = provider.fetch(_default_aoi(), cloud_threshold=0.4)
        assert sample.sample_id == exp_id
        assert sample.aoi["bbox"] == list(exp_bbox)
        assert sample.normalized_features.shape == (12, 13)
        assert sample.mask.shape == (12, 2)
        assert np.isfinite(sample.normalized_features).all()
        assert sample.provenance["verification_status"] == VERIFICATION_STATUS
        # Contiguous monsoon S2 cloud gap length matches expectation
        missing_s2 = np.where(~sample.mask[:, 1])[0]
        assert len(missing_s2) == exp_gap_len
        assert np.all(np.diff(missing_s2) == 1)
        # Partial SAR outage present
        assert 0 < int(sample.mask[:, 0].sum()) < 12
