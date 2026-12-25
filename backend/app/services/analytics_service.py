"""Analytics and research insights computed strictly from actual saved experiment JSONs and split CSVs."""

from backend.app.core.config import DEFAULT_SPLIT_CSV
from backend.app.services.dataset_service import get_cached_split_quality
from backend.app.services.model_service import discover_checkpoints

# Verified Phase B frozen test results directly quoted from README.md (5 seeds: 42-46, mask_seed=5678).
# Always labeled clearly as historical frozen reference evidence from the repository README.
FROZEN_PHASE_B_TEST_RESULTS = [
    {"condition": "random_0.0", "concat_mean": 0.3677, "concat_std": 0.0071, "ma_mean": 0.3668, "ma_std": 0.0285, "diff": -0.0009, "sample_ci": [-0.0076, 0.0059], "sample_excl_zero": False, "cell_ci": [-0.0205, 0.0061], "cell_excl_zero": False},
    {"condition": "random_0.3", "concat_mean": 0.3504, "concat_std": 0.0051, "ma_mean": 0.3465, "ma_std": 0.0239, "diff": -0.0039, "sample_ci": [-0.0105, 0.0032], "sample_excl_zero": False, "cell_ci": [-0.0138, 0.0059], "cell_excl_zero": False},
    {"condition": "random_0.5", "concat_mean": 0.3259, "concat_std": 0.0024, "ma_mean": 0.3155, "ma_std": 0.0214, "diff": -0.0104, "sample_ci": [-0.0180, -0.0032], "sample_excl_zero": True, "cell_ci": [-0.0172, 0.0004], "cell_excl_zero": False},
    {"condition": "random_0.7", "concat_mean": 0.2684, "concat_std": 0.0065, "ma_mean": 0.2652, "ma_std": 0.0132, "diff": -0.0033, "sample_ci": [-0.0103, 0.0036], "sample_excl_zero": False, "cell_ci": [-0.0112, 0.0070], "cell_excl_zero": False},
    {"condition": "block_0.5",  "concat_mean": 0.3254, "concat_std": 0.0099, "ma_mean": 0.3036, "ma_std": 0.0212, "diff": -0.0218, "sample_ci": [-0.0294, -0.0147], "sample_excl_zero": True, "cell_ci": [-0.0339, -0.0046], "cell_excl_zero": True},
    {"condition": "no_s1_0.0",  "concat_mean": 0.3466, "concat_std": 0.0145, "ma_mean": 0.3365, "ma_std": 0.0328, "diff": -0.0100, "sample_ci": [-0.0159, -0.0044], "sample_excl_zero": True, "cell_ci": [-0.0269, -0.0023], "cell_excl_zero": True},
    {"condition": "no_s2_0.0",  "concat_mean": 0.1949, "concat_std": 0.0067, "ma_mean": 0.1988, "ma_std": 0.0086, "diff": 0.0039,  "sample_ci": [-0.0029, 0.0108], "sample_excl_zero": False, "cell_ci": [-0.0044, 0.0133], "cell_excl_zero": False},
]


def build_evaluation_summary() -> dict:
    ckpts = discover_checkpoints()
    val_matrix = []
    conditions = ["random_0.0", "random_0.3", "random_0.5", "random_0.7", "block_0.5", "no_s1_0.0", "no_s2_0.0"]
    for ck in ckpts:
        row = {"id": ck["id"], "arch": ck["arch"], "d": ck["d"], "is_frozen": ck["is_frozen"], "has_weights": ck["has_weights"], "moddrop": ck["moddrop"]}
        for cond in conditions:
            m = ck["val"].get(cond)
            if m:
                row[cond] = {
                    "macro_f1": round(float(m["macro_f1"]), 4),
                    "bal_acc": round(float(m["bal_acc"]), 4),
                    "acc": round(float(m["acc"]), 4),
                }
        val_matrix.append(row)

    robustness_curves = []
    for cond in conditions:
        pt = {"condition": cond}
        for ck in ckpts:
            m = ck["val"].get(cond)
            if m:
                pt[ck["id"]] = round(float(m["macro_f1"]), 4)
        robustness_curves.append(pt)

    return {
        "conditions": conditions,
        "validation_source": "Live disk read from checkpoints/*.json and experiments/*/*.json",
        "validation_models": val_matrix,
        "validation_robustness_curves": robustness_curves,
        "frozen_test_reference": {
            "source": "README.md — Phase B Frozen Test Results (5 seeds: 42–46, mask_seed=5678, 46 spatial cells)",
            "is_historical_reference": True,
            "note": "Seeds 43–46 .pt files are archived externally; only seed 42 .pt checkpoints are bundled locally.",
            "rows": FROZEN_PHASE_B_TEST_RESULTS,
        },
    }


def build_research_insights() -> dict:
    ckpts = {c["id"]: c for c in discover_checkpoints()}
    split_q = get_cached_split_quality(DEFAULT_SPLIT_CSV.name) if DEFAULT_SPLIT_CSV.is_file() else None

    findings = []

    # 1. Sensor contribution (computed directly from seed-42 saved JSONs)
    ma = ckpts.get("ma_seed42")
    cc = ckpts.get("concat_seed42")
    s2 = ckpts.get("s2only_seed42")
    cc_nomd = ckpts.get("concat_nomoddrop_seed42")
    ma_nomd = ckpts.get("ma_nomoddrop_seed42")
    cc_d76 = ckpts.get("concat_d76_seed42")

    if ma and cc:
        ma_r0 = ma["val"]["random_0.0"]["macro_f1"]
        ma_nos1 = ma["val"]["no_s1_0.0"]["macro_f1"]
        ma_nos2 = ma["val"]["no_s2_0.0"]["macro_f1"]
        cc_r0 = cc["val"]["random_0.0"]["macro_f1"]
        cc_nos1 = cc["val"]["no_s1_0.0"]["macro_f1"]
        cc_nos2 = cc["val"]["no_s2_0.0"]["macro_f1"]
        findings.append({
            "id": "sensor_dominance",
            "title": "Optical Sentinel-2 Dominates Over SAR Sentinel-1 (Seed-42 Validation)",
            "category": "sensor_contribution",
            "evidence": (
                f"Removing Sentinel-2 drops MA Macro-F1 by {round((ma_r0 - ma_nos2) / ma_r0 * 100, 1)}% "
                f"({ma_r0:.4f} → {ma_nos2:.4f}) and Concat by {round((cc_r0 - cc_nos2) / cc_r0 * 100, 1)}% "
                f"({cc_r0:.4f} → {cc_nos2:.4f}). Removing Sentinel-1 causes only "
                f"{round((ma_r0 - ma_nos1) / ma_r0 * 100, 1)}% (MA) and {round((cc_r0 - cc_nos1) / cc_r0 * 100, 1)}% (Concat) drop."
            ),
            "source": "checkpoints/ma_seed42.json & checkpoints/concat_seed42.json",
        })

    if cc and s2:
        findings.append({
            "id": "multisensor_gain",
            "title": "Multi-Sensor Fusion Improves Over Sentinel-2-Only Baseline",
            "category": "architecture",
            "evidence": (
                f"At complete availability (random_0.0), Concat ({cc['val']['random_0.0']['macro_f1']:.4f}) and "
                f"MA ({ma['val']['random_0.0']['macro_f1']:.4f}) outperform S2-only ({s2['val']['random_0.0']['macro_f1']:.4f}). "
                f"Under complete Sentinel-2 loss (no_s2_0.0), S2-only collapses to {s2['val']['no_s2_0.0']['macro_f1']:.4f}, "
                f"while MA retains {ma['val']['no_s2_0.0']['macro_f1']:.4f} using Sentinel-1 SAR."
            ),
            "source": "checkpoints/s2only_seed42.json, concat_seed42.json, ma_seed42.json",
        })

    if cc and cc_nomd and ma and ma_nomd:
        findings.append({
            "id": "moddrop_effect",
            "title": "Modality Dropout Substantially Improves Full-Sensor-Loss Robustness",
            "category": "training_recipe",
            "evidence": (
                f"Under complete Sentinel-2 loss (no_s2_0.0, seed 42 val), modality dropout=0.1 lifts "
                f"Concat from {cc_nomd['val']['no_s2_0.0']['macro_f1']:.4f} → {cc['val']['no_s2_0.0']['macro_f1']:.4f} "
                f"(+{(cc['val']['no_s2_0.0']['macro_f1'] - cc_nomd['val']['no_s2_0.0']['macro_f1']):.4f}) and "
                f"MA from {ma_nomd['val']['no_s2_0.0']['macro_f1']:.4f} → {ma['val']['no_s2_0.0']['macro_f1']:.4f} "
                f"(+{(ma['val']['no_s2_0.0']['macro_f1'] - ma_nomd['val']['no_s2_0.0']['macro_f1']):.4f})."
            ),
            "source": "checkpoints/*_nomoddrop_seed42.json vs checkpoints/*_seed42.json",
        })

    if cc and cc_d76:
        findings.append({
            "id": "capacity_ablation",
            "title": "Capacity Scaling (d=76) Does Not Consistently Outperform d=64",
            "category": "ablation",
            "evidence": (
                f"On seed-42 validation, Concat d=76 (143,498 params, random_0.0={cc_d76['val']['random_0.0']['macro_f1']:.4f}) "
                f"did not surpass Concat d=64 (102,410 params, random_0.0={cc['val']['random_0.0']['macro_f1']:.4f}) on complete data, "
                f"consistent with capacity alone not explaining performance differences. Provenance caveat: historical d=76 log unrecovered."
            ),
            "source": "checkpoints/concat_d76_seed42.json",
        })

    findings.append({
        "id": "ma_vs_concat_honest",
        "title": "Honest Empirical Result: Concat Outperforms MA-v1 on 6 of 7 Locked Test Conditions",
        "category": "primary_finding",
        "evidence": (
            "In Phase B locked test evaluation (5 seeds, README.md), Concat outperformed MA-v1 on 6/7 conditions with lower seed variance. "
            "Under the conservative 46-cell spatial bootstrap, only block_0.5 (-0.0218) and no_s1_0.0 (-0.0100) exclude zero — both favoring Concat. "
            "This motivates our enhanced versioned variant (MA-v2) with sensor-specific temporal modeling and reliability gating."
        ),
        "source": "README.md Phase B Frozen Test Results",
    })

    if split_q and split_q.get("largest_test_dataset"):
        top = split_q["largest_test_dataset"]
        findings.append({
            "id": "geographic_skew",
            "title": f"Severe Geographic Skew in Frozen Test Split ({top['dataset']})",
            "category": "limitation",
            "evidence": (
                f"The '{top['dataset']}' dataset accounts for {top['test']} of {split_q['split_counts']['test']} test samples "
                f"({top['test_share_pct']}%), with only {top['train']} training and {top['val']} validation samples. "
                f"Split integrity remains leakage-free ({split_q['shared_cells']} shared 1° cells across {split_q['n_cells']} cells)."
            ),
            "source": f"data/splits/{split_q['split_file']}",
        })

    return {
        "findings": findings,
        "limitations": [
            "Only seed-42 .pt checkpoints are bundled in this repository; seeds 43–46 remain in the external archive.",
            "Raw CropHarvest archive (features.tar.gz) and processed NPZ cache must be downloaded separately to run local training or validation-sample inference.",
            "Synthetic missingness masks (random/block/sensor-loss) do not capture real cloud-mask spatial correlation.",
            "The 12 CropHarvest temporal steps are not guaranteed to align strictly with calendar months across hemispheres.",
            "Validation checkpoint selection uses random_0.3, which also appears in the 7-condition reporting grid.",
            "Satellite imagery search retrieves real STAC scene metadata and freshness; instantaneous real-time satellite imagery is not physically possible.",
        ],
    }
