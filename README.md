# Missing-Aware Multi-Sensor Fusion for Agricultural Satellite Time-Series

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![tests](https://github.com/arungowda2005/satellite-fusions/actions/workflows/tests.yml/badge.svg)

A reproducible, leakage-aware empirical study comparing **Missing-Aware Fusion (MA)** against a **Concatenation (Concat)** baseline for 10-class crop classification using 12-step Sentinel-1 SAR and Sentinel-2 optical time-series under synthetic and realistic observation missingness.

## 1. Problem Statement
Operational satellite monitoring combines optical (Sentinel-2) and radar (Sentinel-1 SAR) time-series, but observations are frequently missing due to cloud cover, acquisition gaps, or sensor outages. This project tests whether explicitly modeling sensor availability with learned missing tokens and bidirectional cross-attention (**MA**) improves missingness robustness over direct early feature concatenation (**Concat**) under a strict spatial holdout split.

## 2. Dataset & Spatial Split
* **Source:** CropHarvest (`data/processed/cache_seed42_cell1.npz`, SHA-256: `e2428d3eabaf0073d07eb633f246aedb5553d4b86df7bdf68ac64ead15879750`).
* **Shape:** `29,749` samples × `12` temporal steps × `13` channels (`2` Sentinel-1 SAR: `VV, VH` + `11` Sentinel-2 optical: `B2–B12`).
* **Classes (10):** `0: beverage_spice`, `1: cereals`, `2: fruits_nuts`, `3: leguminous`, `4: non_crop`, `5: oilseeds`, `6: other`, `7: root_tuber`, `8: sugar`, `9: vegetables_melons`.
* **1° Spatial Cell Split (seed 42):** `20,647` train / `4,518` val / `4,584` test (`46` test cells, zero shared cells). Median nearest-training distance is **32.7 km** (spatial split) vs. **0.23 km** (random split), preventing spatial leakage.

## 3. Models
Both primary models fuse Sentinel-1 and Sentinel-2 and are evaluated side-by-side across 5 training seeds (`42–46`):
* **Missing-Aware Fusion (`MA`, `d=64`, `144,906` params):** Separate S1/S2 encoders (`Linear + LayerNorm + GELU`) → learned missing tokens for unavailable steps + positional embedding → bidirectional cross-attention with a learned null key → fusion layer → 2-layer, 4-head temporal Transformer → mean pooling → 10-class head.
* **Concatenation Baseline (`Concat`, `d=64`, `102,410` params):** Masked 13-channel input → `Linear(13 → d)` + positional embedding → 2-layer, 4-head temporal Transformer → mean pooling → 10-class head.

## 4. Frozen Test Results (Phase B)
All primary models were trained for 40 epochs (AdamW, class-weighted cross-entropy, `moddrop=0.1`) and evaluated once on the locked test split (`mask_seed=5678`). Statistical uncertainty was estimated with 2,000-replicate paired sample-level and conservative 46-cell spatial bootstraps.

| Condition | Concat Macro-F1 (mean ± std) | MA Macro-F1 (mean ± std) | Δ (MA − Concat) | Sample-Level 95% CI (Excl. 0?) | Cell-Level 95% CI (Excl. 0?) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `random_0.0` | `0.3677 ± 0.0071` | `0.3668 ± 0.0285` | `-0.0009` | `[-0.0076, +0.0059]` (No) | `[-0.0205, +0.0061]` (No) |
| `random_0.3` | `0.3504 ± 0.0051` | `0.3465 ± 0.0239` | `-0.0039` | `[-0.0105, +0.0032]` (No) | `[-0.0138, +0.0059]` (No) |
| `random_0.5` | `0.3259 ± 0.0024` | `0.3155 ± 0.0214` | `-0.0104` | `[-0.0180, -0.0032]` (**Yes**) | `[-0.0172, +0.0004]` (No) |
| `random_0.7` | `0.2684 ± 0.0065` | `0.2652 ± 0.0132` | `-0.0033` | `[-0.0103, +0.0036]` (No) | `[-0.0112, +0.0070]` (No) |
| `block_0.5` | `0.3254 ± 0.0099` | `0.3036 ± 0.0212` | `-0.0218` | `[-0.0294, -0.0147]` (**Yes**) | `[-0.0339, -0.0046]` (**Yes**) |
| `no_s1_0.0` | `0.3466 ± 0.0145` | `0.3365 ± 0.0328` | `-0.0100` | `[-0.0159, -0.0044]` (**Yes**) | `[-0.0269, -0.0023]` (**Yes**) |
| `no_s2_0.0` | `0.1949 ± 0.0067` | `0.1988 ± 0.0086` | `+0.0039` | `[-0.0029, +0.0108]` (No) | `[-0.0044, +0.0133]` (No) |

**Key takeaway:** `Concat` outperformed `MA` in **6 of 7** conditions with lower seed variance. Under the conservative 46-cell spatial bootstrap, only `block_0.5` and `no_s1_0.0` exclude zero (both favoring `Concat`). Removing Sentinel-2 degrades Macro-F1 by ~46–47%, vs. ~6–8% when removing Sentinel-1.

## 5. Validation vs. Test & Follow-Up Investigations (Phases C & D)
* **Analysis Status:** Phase B followed the locked test protocol. Phase C was a pre-registered, validation-only experiment. Phase D test analyses are post-hoc and exploratory; no model or setting was changed as a result.
* **Phase C (Rejected):** Training MA with contiguous S2 block-mask augmentation (`block_prob=0.5`, seeds `42–44`) yielded `+0.0002` Macro-F1 on `block_0.5` validation (`1/3` seed wins) and higher variance; rejected per protocol.
* **Phase D — Realistic Missingness:** `Concat` outperformed `MA` across all 4 post-hoc scenarios: 4-step optical gap (`0.3351` vs. `0.3153`), 6-step optical gap (`0.3060` vs. `0.2940`), periodic gaps (`0.3463` vs. `0.3421`), and 3-step dual-sensor burst (`0.3386` vs. `0.3292`).
* **Phase D — Geographic Skew:** `reunion-france` comprises `44.61%` of the test split (`2,045` samples) with only `193` training and `0` validation samples. Excluding it lifts `Concat` to `0.5080` (`random_0.0`) and widens its lead under `block_0.5` (`-0.0296`).
* **Phase D — Ablations (3 seeds):** Multi-sensor fusion (`concat_d64`: `0.3662`) beats `s2only_d64` (`0.3347`); modality dropout improved robustness when an entire sensor was missing (`0.1905` vs. `0.1298` on `no_s2_0.0`); scaling `Concat` to `d=76` (`143,498` params) was consistent with larger capacity not helping under this split (`3` seeds; `d76` provenance caveat).

## 6. Limitations
* Severe spatial skew in the test split (`reunion-france` = `44.61%` of test).
* All missingness masks are synthetic; no claim is made regarding real satellite cloud-mask robustness.
* The 12 temporal steps are not verified against calendar months.
* Primary models were trained on a single 1-degree spatial split (`seed 42`).

## 7. Quick Start & Reproduction
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run unit tests
python -m pytest -q

# 3. Launch interactive Streamlit demo (requires cache + seed-42 checkpoints in checkpoints/)
python -m streamlit run app/streamlit_app.py

# 4. Run terminal CLI demo fallback
python -m src.demo_cli

# 5. Run live/replay streaming CLI demo (unverified outside split-v1 test set)
python -m src.demo_cli --live --watch-dir data/replay --steps 2
```

For real-time ingestion, environment variables, replay formats, and rate-limit/fallback behavior, see [docs/REALTIME_PIPELINE.md](docs/REALTIME_PIPELINE.md).
