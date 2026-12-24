"""Interactive Streamlit showcase for satellite-fusions.

Includes three modes:
  1. Live / Real-Time Feed (Out-of-Freeze): replay/file-watch, offline val replay,
     or env-configured live API with 12 x [S1, S2] availability heatmap and
     side-by-side S2-only / Concat / MA predictions above the fold.
  2. Cached Validation Sandbox: frozen split-v1 validation split explorer
     (properly normalized with training stats and masked before inference).
  3. Research & Caveats: frozen Phase B test table, Phase C ma_blockaug rejection,
     and Phase D geographic skew (reunion-france 44.61%), realistic missingness,
     and ablation caveats.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.data import apply_mask, load_cache, make_masks, normalize
from src.realtime_ingest import (
    AOISpec,
    CacheValReplayProvider,
    DEFAULT_CACHE_PATH,
    DEFAULT_CLASSES,
    LiveAPIProvider,
    ReplayFileWatchProvider,
    default_date_window,
)
from src.realtime_service import (
    DEFAULT_CKPT_DIR,
    LIVE_DISCLAIMER,
    RealtimeInferenceService,
    summarize_mask,
)

st.set_page_config(
    page_title="Satellite Fusion — Live & Validation Showcase",
    layout="wide",
)

PHASE_B_ROWS = [
    {
        "Condition": "random_0.0",
        "Concat Macro-F1": 0.3677,
        "Concat Std": 0.0071,
        "MA Macro-F1": 0.3668,
        "MA Std": 0.0285,
        "Delta (MA - Concat)": -0.0009,
        "Sample 95% CI": "[-0.0076, +0.0059] (No)",
        "Cell 95% CI (46 cells)": "[-0.0205, +0.0061] (No)",
    },
    {
        "Condition": "random_0.3",
        "Concat Macro-F1": 0.3504,
        "Concat Std": 0.0051,
        "MA Macro-F1": 0.3465,
        "MA Std": 0.0239,
        "Delta (MA - Concat)": -0.0039,
        "Sample 95% CI": "[-0.0105, +0.0032] (No)",
        "Cell 95% CI (46 cells)": "[-0.0138, +0.0059] (No)",
    },
    {
        "Condition": "random_0.5",
        "Concat Macro-F1": 0.3259,
        "Concat Std": 0.0024,
        "MA Macro-F1": 0.3155,
        "MA Std": 0.0214,
        "Delta (MA - Concat)": -0.0104,
        "Sample 95% CI": "[-0.0180, -0.0032] (Yes)",
        "Cell 95% CI (46 cells)": "[-0.0172, +0.0004] (No)",
    },
    {
        "Condition": "random_0.7",
        "Concat Macro-F1": 0.2684,
        "Concat Std": 0.0065,
        "MA Macro-F1": 0.2652,
        "MA Std": 0.0132,
        "Delta (MA - Concat)": -0.0033,
        "Sample 95% CI": "[-0.0103, +0.0036] (No)",
        "Cell 95% CI (46 cells)": "[-0.0112, +0.0070] (No)",
    },
    {
        "Condition": "block_0.5",
        "Concat Macro-F1": 0.3254,
        "Concat Std": 0.0099,
        "MA Macro-F1": 0.3036,
        "MA Std": 0.0212,
        "Delta (MA - Concat)": -0.0218,
        "Sample 95% CI": "[-0.0294, -0.0147] (Yes)",
        "Cell 95% CI (46 cells)": "[-0.0339, -0.0046] (Yes)",
    },
    {
        "Condition": "no_s1_0.0",
        "Concat Macro-F1": 0.3466,
        "Concat Std": 0.0145,
        "MA Macro-F1": 0.3365,
        "MA Std": 0.0328,
        "Delta (MA - Concat)": -0.0100,
        "Sample 95% CI": "[-0.0159, -0.0044] (Yes)",
        "Cell 95% CI (46 cells)": "[-0.0269, -0.0023] (Yes)",
    },
    {
        "Condition": "no_s2_0.0",
        "Concat Macro-F1": 0.1949,
        "Concat Std": 0.0067,
        "MA Macro-F1": 0.1988,
        "MA Std": 0.0086,
        "Delta (MA - Concat)": +0.0039,
        "Sample 95% CI": "[-0.0029, +0.0108] (No)",
        "Cell 95% CI (46 cells)": "[-0.0044, +0.0133] (No)",
    },
]

PHASE_D_MISSINGNESS_ROWS = [
    {"Scenario": "4-step optical gap", "Concat Macro-F1": 0.3351, "MA Macro-F1": 0.3153},
    {"Scenario": "6-step optical gap", "Concat Macro-F1": 0.3060, "MA Macro-F1": 0.2940},
    {"Scenario": "Periodic gaps", "Concat Macro-F1": 0.3463, "MA Macro-F1": 0.3421},
    {"Scenario": "3-step dual-sensor burst", "Concat Macro-F1": 0.3386, "MA Macro-F1": 0.3292},
]

KARNATAKA_AOI_PRESETS: dict[str, dict[str, Any] | None] = {
    "Bengaluru Rural / Kattigenahalli": {
        "name": "karnataka-bengaluru-rural-kattigenahalli",
        "bbox": (77.55, 13.10, 77.70, 13.22),
        "lat": 13.16,
        "lon": 77.625,
    },
    "Koppal (agricultural belt)": {
        "name": "karnataka-koppal-ag-belt",
        "bbox": (76.00, 15.20, 76.60, 15.80),
        "lat": 15.50,
        "lon": 76.30,
    },
    "Raichur": {
        "name": "karnataka-raichur",
        "bbox": (77.20, 16.05, 77.55, 16.35),
        "lat": 16.20,
        "lon": 77.375,
    },
    "Custom": None,
}


def _apply_aoi_preset() -> None:
    preset_label = st.session_state.get("live_aoi_preset", "Custom")
    spec = KARNATAKA_AOI_PRESETS.get(preset_label)
    if spec is None:
        return
    min_lon, min_lat, max_lon, max_lat = spec["bbox"]
    st.session_state["live_aoi_name"] = spec["name"]
    st.session_state["live_lat"] = float(spec["lat"])
    st.session_state["live_lon"] = float(spec["lon"])
    st.session_state["live_bbox_text"] = f"{min_lon:.2f},{min_lat:.2f},{max_lon:.2f},{max_lat:.2f}"


def _parse_bbox_input(raw: str) -> tuple[float, float, float, float] | None:
    text = raw.strip()
    if not text:
        return None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError("Bounding box must have 4 comma-separated floats: min_lon,min_lat,max_lon,max_lat")
    return (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))


@st.cache_data
def get_cache(path_str: str) -> dict[str, Any]:
    data = load_cache(path_str)
    classes = (
        [str(c) for c in data["classes"]]
        if "classes" in data and data["classes"] is not None
        else list(DEFAULT_CLASSES)
    )
    return {
        "X": data["X"],
        "y": data["y"],
        "split": data["split"],
        "mean": data["mean"],
        "std": data["std"],
        "classes": classes,
        "fname": data["fname"] if "fname" in data else None,
    }


@st.cache_resource(max_entries=1)
def get_service(ckpt_dir: str, cache_path: str) -> RealtimeInferenceService:
    return RealtimeInferenceService(ckpt_dir=ckpt_dir, cache_path=cache_path)


def _render_mask_heatmap(
    mask_np: np.ndarray,
    key: str,
    s1_status: list[str] | None = None,
    s2_status: list[str] | None = None,
    cloud_fractions: list[float | None] | None = None,
) -> None:
    """Render a 12 x [S1, S2] availability heatmap with numeric labels and text status."""
    m = np.asarray(mask_np, dtype=bool)
    rows = []
    for t in range(12):
        s1_val = int(m[t, 0])
        s2_val = int(m[t, 1])
        s1_note = s1_status[t] if s1_status and t < len(s1_status) else ("observed" if s1_val else "missing")
        s2_note = s2_status[t] if s2_status and t < len(s2_status) else ("observed" if s2_val else "missing")
        cf = cloud_fractions[t] if cloud_fractions and t < len(cloud_fractions) else None
        cf_text = f"{cf:.2f}" if cf is not None else "n/a"
        rows.append({"step": f"M{t}", "sensor": "S1 (SAR)", "available": s1_val, "detail": f"S1: {s1_note}"})
        rows.append(
            {
                "step": f"M{t}",
                "sensor": "S2 (Optical)",
                "available": s2_val,
                "detail": f"S2: {s2_note} (cloud: {cf_text})",
            }
        )
    df_hm = pd.DataFrame(rows)
    s1_obs = int(m[:, 0].sum())
    s2_obs = int(m[:, 1].sum())

    st.echarts_chart(
        {
            "tooltip": {"position": "top", "formatter": "{@detail}"},
            "dataset": {"source": df_hm},
            "grid": {"top": 24, "bottom": 42, "left": 96, "right": 24},
            "xAxis": {"type": "category", "name": "Monthly step"},
            "yAxis": {"type": "category"},
            "visualMap": {
                "type": "piecewise",
                "orient": "horizontal",
                "left": "center",
                "bottom": 0,
                "pieces": [
                    {"value": 0, "label": "Missing / masked (0)", "color": "#d9534f"},
                    {"value": 1, "label": "Observed (1)", "color": "#2e8b57"},
                ],
                "dimension": "available",
            },
            "series": [
                {
                    "type": "heatmap",
                    "name": "Availability",
                    "encode": {"x": "step", "y": "sensor", "value": "available"},
                    "label": {"show": True},
                    "emphasis": {"itemStyle": {"shadowBlur": 6, "shadowColor": "rgba(0,0,0,0.25)"}},
                }
            ],
        },
        height=205,
        key=key,
        alt=f"Sensor availability across 12 monthly steps: Sentinel-1 has {s1_obs} of 12 observed and Sentinel-2 has {s2_obs} of 12 observed",
    )


def _render_prediction_cards(
    predictions: dict[str, dict[str, Any]],
    key_prefix: str,
    true_class: str | None = None,
) -> None:
    """Render side-by-side S2-only / Concat / MA prediction cards above the fold."""
    labels = list(predictions.keys())
    if not labels:
        st.warning("No models loaded from checkpoints directory.", title="Models unavailable")
        return

    cols = st.columns(len(labels), border=True)
    for col, label in zip(cols, labels):
        pred = predictions[label]
        cls_name = pred["prediction"]
        conf = float(pred["confidence"])
        lat_ms = pred.get("latency_ms")
        top3 = pred.get("top3", [])

        with col:
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"**{label}**")
                if true_class is not None:
                    if cls_name == true_class:
                        st.badge("Matches val label", icon=":material/check_circle:", color="green")
                    else:
                        st.badge("Mismatch", icon=":material/cancel:", color="red")

            st.metric(
                "Predicted class",
                cls_name,
                f"{conf * 100:.1f}% confidence",
                help=f"Top-1 softmax probability for {label}",
            )
            if lat_ms is not None:
                st.caption(f"Latency: `{lat_ms:.2f} ms`")

            if top3:
                df_top = pd.DataFrame(
                    {
                        "class": [item["label"] for item in reversed(top3)],
                        "probability": [float(item["probability"]) for item in reversed(top3)],
                    }
                )
                st.echarts_chart(
                    {
                        "dataset": {"source": df_top},
                        "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                        "grid": {"top": 8, "bottom": 20, "left": 115, "right": 34},
                        "xAxis": {"type": "value", "min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
                        "yAxis": {"type": "category"},
                        "series": [
                            {
                                "type": "bar",
                                "encode": {"x": "probability", "y": "class"},
                                "label": {"show": True, "position": "right", "formatter": "percent"},
                            }
                        ],
                    },
                    height=135,
                    key=f"{key_prefix}_{label}",
                    alt=f"{label} top-3 class probabilities led by {cls_name} at {conf * 100:.1f} percent",
                )


def _get_live_provider(
    provider_label: str,
    watch_path: str,
    replay_scenario: str,
) -> ReplayFileWatchProvider | CacheValReplayProvider | LiveAPIProvider:
    state_sig = (provider_label, watch_path, replay_scenario)
    if st.session_state.get("live_provider_sig") != state_sig:
        if provider_label == "Replay / file-watch":
            st.session_state["live_provider_obj"] = ReplayFileWatchProvider(
                path=watch_path, cache_path=DEFAULT_CACHE_PATH
            )
        elif provider_label == "Offline val replay":
            st.session_state["live_provider_obj"] = CacheValReplayProvider(
                cache_path=DEFAULT_CACHE_PATH, scenario=replay_scenario, seed=42
            )
        else:
            st.session_state["live_provider_obj"] = LiveAPIProvider(cache_path=DEFAULT_CACHE_PATH)
        st.session_state["live_provider_sig"] = state_sig
        st.session_state["live_poll_count"] = 0
    return st.session_state["live_provider_obj"]


# --- Header ---
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("Satellite Fusion Showcase", anchor=False)
    st.badge("Frozen split-v1 weights", icon=":material/lock:", color="blue")

st.caption(
    "12-step Sentinel-1 SAR (VV, VH) + Sentinel-2 optical (B2–B12) crop classification · "
    "monthly feature tensors `(12, 13)`, not raw satellite imagery."
)

view_mode = st.segmented_control(
    "Application mode",
    [
        ":material/sensors: Live / Real-Time Feed",
        ":material/science: Cached Validation Sandbox",
        ":material/menu_book: Research & Caveats",
    ],
    default=":material/sensors: Live / Real-Time Feed",
    required=True,
    key="app_mode",
    label_visibility="collapsed",
)

service = get_service(str(DEFAULT_CKPT_DIR), str(DEFAULT_CACHE_PATH))

# ==============================================================================
# MODE 1: LIVE / REAL-TIME FEED
# ==============================================================================
if view_mode == ":material/sensors: Live / Real-Time Feed":
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge("Live (Out-of-Freeze)", icon=":material/sensors:", color="orange")
        st.caption(LIVE_DISCLAIMER)

    st.warning(
        "Predictions in this tab are **unverified outside the frozen `split-v1` test set**. "
        "Always inspect the `12 × [S1, S2]` availability mask, cloud rejections, and normalization source below.",
        title="Out-of-freeze inference notice",
    )

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.4, 1.0, 1.0, 1.2], vertical_alignment="bottom")
        with c1:
            provider_choice = st.selectbox(
                "Data feed provider",
                ["Replay / file-watch", "Offline val replay", "Live API (env config)"],
                index=0,
                key="live_provider_choice",
            )
        with c2:
            auto_poll = st.toggle("Auto-poll", value=False, key="live_auto_poll")
        with c3:
            poll_interval = st.selectbox(
                "Poll interval",
                [2, 5, 10, 30],
                index=1,
                format_func=lambda s: f"{s}s",
                key="live_poll_interval",
            )
        with c4:
            cloud_threshold = st.slider(
                "Cloud mask cutoff",
                min_value=0.0,
                max_value=1.0,
                value=0.40,
                step=0.05,
                key="live_cloud_thr",
            )

        s_def, e_def = default_date_window()
        default_preset = "Bengaluru Rural / Kattigenahalli"
        default_spec = KARNATAKA_AOI_PRESETS[default_preset]
        assert default_spec is not None
        st.session_state.setdefault("live_aoi_preset", default_preset)
        st.session_state.setdefault("live_aoi_name", default_spec["name"])
        st.session_state.setdefault("live_lat", float(default_spec["lat"]))
        st.session_state.setdefault("live_lon", float(default_spec["lon"]))
        st.session_state.setdefault(
            "live_bbox_text",
            ",".join(f"{v:.2f}" for v in default_spec["bbox"]),
        )

        p1, p2, p3 = st.columns([1.3, 1.3, 1.1], vertical_alignment="bottom")
        with p1:
            aoi_preset = st.selectbox(
                "Karnataka AOI preset",
                list(KARNATAKA_AOI_PRESETS.keys()),
                key="live_aoi_preset",
                on_change=_apply_aoi_preset,
            )
        with p2:
            aoi_name = st.text_input("AOI name", key="live_aoi_name")
        with p3:
            bbox_text = st.text_input(
                "Bounding box (min_lon,min_lat,max_lon,max_lat)",
                key="live_bbox_text",
                help="Leave blank to build a ±0.05° box around center latitude/longitude.",
            )

        d1, d2, d3, d4 = st.columns([1.0, 1.0, 1.0, 1.0], vertical_alignment="bottom")
        with d1:
            lat = st.number_input("Center latitude", min_value=-90.0, max_value=90.0, step=0.05, key="live_lat")
        with d2:
            lon = st.number_input("Center longitude", min_value=-180.0, max_value=180.0, step=0.05, key="live_lon")
        with d3:
            start_d = st.date_input("Start date", value=date.fromisoformat(s_def), key="live_start_date")
        with d4:
            end_d = st.date_input(
                "End date",
                value=max(date.fromisoformat(e_def), date.fromisoformat(s_def) + timedelta(days=1)),
                key="live_end_date",
            )

        watch_path = "data/replay"
        replay_scenario = "cloudy_block"
        if provider_choice == "Replay / file-watch":
            watch_path = st.text_input(
                "Watched folder or NDJSON/GeoJSON file path",
                value="data/replay",
                key="live_watch_path",
            )
        elif provider_choice == "Offline val replay":
            replay_scenario = st.selectbox(
                "Simulated missingness scenario (val split only)",
                ["cloudy_block", "sar_outage", "random_gaps", "normal"],
                index=0,
                key="live_replay_scenario",
            )
        else:
            st.caption(
                "Reads `SATFUSION_STAC_URL`, `SATFUSION_FEATURE_API_URL`, and `SATFUSION_API_KEY` from environment variables. "
                "STAC metadata-only mode leaves band tensors masked rather than fabricating reflectance values; "
                "degrades gracefully to a masked fallback record if unconfigured or rate-limited."
            )

    aoi_error: str | None = None
    aoi: AOISpec | None = None
    if end_d < start_d:
        aoi_error = "End date cannot be earlier than start date."
    else:
        try:
            preset_spec = KARNATAKA_AOI_PRESETS.get(aoi_preset)
            parsed_bbox = _parse_bbox_input(bbox_text)
            if parsed_bbox is not None:
                aoi = AOISpec(
                    name=aoi_name or "custom-aoi",
                    bbox=parsed_bbox,
                    start_date=start_d.isoformat(),
                    end_date=end_d.isoformat(),
                )
            elif preset_spec is not None:
                aoi = AOISpec(
                    name=aoi_name or preset_spec["name"],
                    bbox=preset_spec["bbox"],
                    start_date=start_d.isoformat(),
                    end_date=end_d.isoformat(),
                )
            else:
                aoi = AOISpec.from_center(
                    lat=float(lat),
                    lon=float(lon),
                    name=aoi_name or "custom-aoi",
                    start_date=start_d.isoformat(),
                    end_date=end_d.isoformat(),
                )
        except ValueError as exc:
            aoi_error = str(exc)

    if aoi_error is not None or aoi is None:
        st.error(aoi_error or "Invalid AOI configuration.", title="Invalid AOI / date window")
    else:
        provider = _get_live_provider(provider_choice, watch_path, replay_scenario)

        run_every = f"{poll_interval}s" if auto_poll else None

        @st.fragment(run_every=run_every)
        def live_feed_panel() -> None:
            btn_col, status_col = st.columns([0.22, 0.78], vertical_alignment="center")
            with btn_col:
                st.button("Poll now", icon=":material/refresh:", key="live_poll_btn", width="stretch")

            sample = provider.fetch(aoi, cloud_threshold=float(cloud_threshold))
            result = service.predict_sample(sample)
            st.session_state["live_poll_count"] = int(st.session_state.get("live_poll_count", 0)) + 1
            poll_num = st.session_state["live_poll_count"]
            prov = result.provenance
            ms = result.mask_summary

            with status_col:
                state_text = f"Polling every {poll_interval}s" if auto_poll else "Manual poll mode"
                bbox_str = (
                    ", ".join(f"{v:.2f}" for v in result.aoi["bbox"])
                    if result.aoi.get("bbox")
                    else "n/a"
                )
                st.caption(
                    f"**Status:** {state_text} · **Poll #{poll_num}** · `{result.inferred_at_utc}` · "
                    f"**AOI:** `{result.aoi['name']}` ({result.aoi['lat']:.3f}, {result.aoi['lon']:.3f}) · "
                    f"**bbox:** `[{bbox_str}]` · "
                    f"**Window:** `{result.date_window['start_date']}..{result.date_window['end_date']}`"
                )

            # Summary KPI row
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Sample ID", result.sample_id, border=True)
            k2.metric(
                "S1 availability",
                f"{ms['s1_observed']}/12",
                f"{ms['s1_availability_pct']}% observed",
                delta_color="off",
                border=True,
            )
            k3.metric(
                "S2 availability",
                f"{ms['s2_observed']}/12",
                f"{ms['s2_availability_pct']}% observed",
                delta_color="off",
                border=True,
            )
            k4.metric(
                "Total latency",
                f"{result.total_latency_ms:.1f} ms",
                f"norm: {prov.get('norm_source')}",
                delta_color="off",
                border=True,
            )

            if prov.get("fallback_used"):
                st.error(
                    f"Fallback active: {prov.get('fallback_reason')}",
                    title="Sensor / API feed degraded",
                )
            elif prov.get("norm_source") != "training_cache":
                st.warning(
                    "Training cache statistics were unavailable; using per-scene fallback normalization.",
                    title="Uncalibrated normalization fallback",
                )

            st.subheader("Side-by-side model predictions")
            _render_prediction_cards(
                result.predictions,
                key_prefix="live_pred",
                true_class=prov.get("replay_true_class"),
            )

            st.subheader("Live availability mask (12 monthly steps × [S1, S2])")
            _render_mask_heatmap(
                sample.mask,
                key="live_mask_heatmap",
                s1_status=prov.get("per_step_s1_status"),
                s2_status=prov.get("per_step_s2_status"),
                cloud_fractions=prov.get("cloud_fractions"),
            )

            prov_exp = st.expander("Provenance, cloud/gap notes & JSON payload", on_change="rerun")
            if prov_exp.open:
                with prov_exp:
                    warnings = prov.get("warnings") or []
                    if warnings:
                        for w in warnings:
                            st.caption(f"• {w}")
                    step_rows = []
                    s1_st = prov.get("per_step_s1_status", [])
                    s2_st = prov.get("per_step_s2_status", [])
                    cfs = prov.get("cloud_fractions", [])
                    for t in range(12):
                        step_rows.append(
                            {
                                "Step": f"M{t}",
                                "S1 observed": int(sample.mask[t, 0]),
                                "S1 status": s1_st[t] if t < len(s1_st) else "",
                                "S2 observed": int(sample.mask[t, 1]),
                                "S2 status": s2_st[t] if t < len(s2_st) else "",
                                "Cloud fraction": cfs[t] if t < len(cfs) else None,
                            }
                        )
                    st.dataframe(
                        pd.DataFrame(step_rows),
                        hide_index=True,
                        width="stretch",
                        alt="Per-month availability status and cloud fractions for current live poll",
                    )
                    st.json(result.to_dict())

        live_feed_panel()


# ==============================================================================
# MODE 2: CACHED VALIDATION SANDBOX
# ==============================================================================
elif view_mode == ":material/science: Cached Validation Sandbox":
    cache = get_cache(str(DEFAULT_CACHE_PATH))
    X_all, y_all, split_all = cache["X"], cache["y"], cache["split"]
    mean_stats, std_stats, classes = cache["mean"], cache["std"], cache["classes"]

    val_idx = np.where(split_all == "val")[0]
    with st.container(border=True):
        s_col, m_col = st.columns([1.0, 1.4], vertical_alignment="bottom")
        with s_col:
            sample_pos = st.selectbox(
                "Validation sample index",
                options=list(range(len(val_idx))),
                index=0,
                key="sample_sel",
            )
        with m_col:
            mode = st.segmented_control(
                "Missingness scenario",
                ["normal", "no S1", "no S2", "block gap", "manual mask"],
                default="normal",
                required=True,
                key="mode_sel",
            )

    k = int(val_idx[sample_pos])
    x_raw = X_all[k]
    y_true = int(y_all[k])
    true_label = classes[y_true]

    if mode == "normal":
        mask_np = np.ones((12, 2), dtype=bool)
    elif mode == "no S1":
        mask_np = np.asarray(make_masks(1, "no_s1", 0.0, 0))[0]
    elif mode == "no S2":
        mask_np = np.asarray(make_masks(1, "no_s2", 0.0, 0))[0]
    elif mode == "block gap":
        mask_np = np.asarray(make_masks(1, "block", 0.5, 1234))[0]
    else:
        mask_np = np.zeros((12, 2), dtype=bool)
        cols = st.columns(2)
        with cols[0]:
            s1_steps = st.multiselect("Active S1 steps (0–11)", list(range(12)), default=list(range(12)), key="s1_ms")
        with cols[1]:
            s2_steps = st.multiselect("Active S2 steps (0–11)", list(range(12)), default=list(range(12)), key="s2_ms")
        if s1_steps:
            mask_np[s1_steps, 0] = True
        if s2_steps:
            mask_np[s2_steps, 1] = True

    mask_np = np.asarray(mask_np, dtype=bool)
    x_norm = normalize(x_raw[None, :, :], mean_stats, std_stats)
    x_masked = apply_mask(x_norm, mask_np[None, :, :])[0]

    ms = summarize_mask(mask_np)
    st.info(
        f"**True validation class:** `{true_label}` · Sample `{k}` from `split == 'val'` (`cache_seed42_cell1.npz`) · "
        f"Normalized with **training-only cache mean/std** and masked before inference · "
        f"S1 `{ms['s1_observed']}/12`, S2 `{ms['s2_observed']}/12`.",
        title="Frozen split-v1 validation sample (test split untouched)",
    )

    x_t = torch.from_numpy(np.ascontiguousarray(x_masked)).unsqueeze(0)
    m_t = torch.from_numpy(np.ascontiguousarray(mask_np)).unsqueeze(0)

    preds: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for label, model in service.models.items():
            logits = model(x_t, m_t)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            order = np.argsort(probs)[::-1]
            top_idx = int(order[0])
            preds[label] = {
                "prediction": classes[top_idx],
                "class_id": top_idx,
                "confidence": round(float(probs[top_idx]), 4),
                "top3": [
                    {
                        "class_id": int(i),
                        "label": classes[int(i)],
                        "probability": round(float(probs[int(i)]), 4),
                    }
                    for i in order[:3]
                ],
            }

    st.subheader("Side-by-side model predictions")
    _render_prediction_cards(preds, key_prefix="val_pred", true_class=true_label)

    st.subheader("Availability mask (12 monthly steps × [S1, S2])")
    _render_mask_heatmap(mask_np, key="val_mask_heatmap")

    val_exp = st.expander("Provenance & mask matrix", on_change="rerun")
    if val_exp.open:
        with val_exp:
            st.caption(f"Cache: `{DEFAULT_CACHE_PATH}` | Raw shape: `{x_raw.shape}` | Norm source: `training_cache`")
            df_mask = pd.DataFrame(
                {"Step": [f"M{t}" for t in range(12)], "S1": mask_np[:, 0].astype(int), "S2": mask_np[:, 1].astype(int)}
            )
            st.dataframe(
                df_mask,
                hide_index=True,
                width="stretch",
                alt="Binary Sentinel-1 and Sentinel-2 availability matrix for selected validation sample",
            )


# ==============================================================================
# MODE 3: RESEARCH & CAVEATS
# ==============================================================================
else:
    st.subheader("Phase B — Frozen locked test results (`split-v1`, 5 seeds, `mask_seed=5678`)")
    st.caption(
        "Primary comparison across seeds 42–46 (40 epochs, AdamW, class-weighted CE, `moddrop=0.1`). "
        "Paired 2,000-replicate sample-level and conservative 46-cell spatial bootstraps. "
        "**Concat outperformed MA in 6 of 7 conditions** with lower seed variance."
    )

    df_b = pd.DataFrame(PHASE_B_ROWS)
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": df_b[["Condition", "Concat Macro-F1", "MA Macro-F1"]]},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "min": 0, "max": 0.45, "name": "Macro-F1"},
            "series": [
                {"type": "bar", "name": "Concat (d=64)", "encode": {"x": "Condition", "y": "Concat Macro-F1"}},
                {"type": "bar", "name": "MA (d=64)", "encode": {"x": "Condition", "y": "MA Macro-F1"}},
            ],
        },
        height=300,
        key="phase_b_chart",
        alt="Phase B frozen test Macro-F1 comparing Concat and MA across 7 conditions; Concat leads in 6 of 7",
    )

    st.dataframe(
        df_b,
        hide_index=True,
        width="stretch",
        alt="Frozen Phase B test Macro-F1 table with standard deviations and 95 percent bootstrap confidence intervals",
    )

    c_left, c_right = st.columns(2, border=True)
    with c_left:
        st.subheader("Phase C — `ma_blockaug` (Rejected)")
        st.badge("Validation-only · Rejected per protocol", icon=":material/block:", color="red")
        st.markdown(
            "- Pre-registered experiment training `MA` with contiguous Sentinel-2 block-mask augmentation (`block_prob=0.5`, seeds 42–44).\n"
            "- Result on `block_0.5` validation: **+0.0002 Macro-F1** (`1/3` seed wins) with higher variance.\n"
            "- Rejected; primary model architecture and training recipe were **not changed**."
        )
    with c_right:
        st.subheader("Phase D — Geographic Skew (`reunion-france`)")
        st.badge("Post-hoc exploratory finding", icon=":material/public:", color="orange")
        st.markdown(
            "- **`reunion-france` comprises 44.61% of the test split** (`2,045` of `4,584` samples), "
            "while having only `193` training samples and `0` validation samples.\n"
            "- Excluding `reunion-france` lifts `Concat` to **`0.5080`** (`random_0.0`) "
            "and widens its lead under `block_0.5` (**`-0.0296`**)."
        )

    st.subheader("Phase D — Realistic missingness & ablations")
    d_left, d_right = st.columns([1.2, 1.0], border=True)
    with d_left:
        df_d = pd.DataFrame(PHASE_D_MISSINGNESS_ROWS)
        st.markdown("**Post-hoc realistic missingness scenarios**")
        st.dataframe(
            df_d,
            hide_index=True,
            width="stretch",
            alt="Phase D post-hoc realistic missingness Macro-F1 where Concat outperforms MA in all 4 scenarios",
        )
    with d_right:
        st.markdown("**Ablations (3 seeds) & provenance notes**")
        st.markdown(
            "- Multi-sensor fusion (`concat_d64`: `0.3662`) beats `s2only_d64` (`0.3347`).\n"
            "- Modality dropout improves full-sensor outage robustness (`0.1905` vs. `0.1298` on `no_s2_0.0`).\n"
            "- Scaling `Concat` to `d=76` (`143,498` params) showed larger capacity did not help on this split "
            "(*caveat*: exact historical training command/log for `d=76` was not recovered)."
        )

    with st.container(border=True):
        st.markdown("**Key limitations & reproducibility guardrails**")
        st.markdown(
            "- All frozen evaluation masks are synthetic; **no claim** is made regarding real satellite cloud-mask robustness.\n"
            "- The 12 temporal steps in `cache_seed42_cell1.npz` are not verified against calendar months.\n"
            "- Primary models were trained on a single 1° spatial cell split (`seed 42`).\n"
            "- Live/real-time predictions in this app use frozen `seed-42` checkpoints and are explicitly labeled **Live (Out-of-Freeze)**."
        )
