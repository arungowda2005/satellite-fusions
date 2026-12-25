"""Unified repo-relative evaluation suite supporting all 12 missingness conditions,
per-class metrics, confusion matrices, robustness degradation, and paired sample/cell bootstraps."""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import apply_mask, load_cache, make_scenario_masks, normalize
from src.models import build_model_from_meta

ALL_SCENARIOS = [
    "complete",
    "random_0.1",
    "random_0.3",
    "random_0.5",
    "random_0.7",
    "block_0.5",
    "s2_gap_4",
    "s2_gap_6",
    "no_s1_0.0",
    "no_s2_0.0",
    "partial_s1_0.5",
    "partial_s2_0.5",
    "periodic",
    "dual_burst_3",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _weighted_macro_f1_batch(y_true, y_pred, weights, classes):
    f1_values = []
    for cls in classes:
        tm = y_true == cls
        pm = y_pred == cls
        support = weights[:, tm].sum(axis=1)
        pred_sup = weights[:, pm].sum(axis=1)
        tp = weights[:, tm & pm].sum(axis=1)
        denom = support + pred_sup
        f1_cls = np.divide(
            2.0 * tp,
            denom,
            out=np.zeros_like(tp, dtype=np.float64),
            where=denom > 0,
        )
        f1_values.append(f1_cls)
    return np.mean(np.stack(f1_values, axis=1), axis=1)


def paired_bootstrap(yt, pred_a, pred_b, n_classes=10, cells=None, n_boot=2000, seed=20261129):
    """Compute paired sample-level AND optional spatial cell-level 95% bootstrap CIs (A - B)."""
    rng = np.random.default_rng(seed)
    classes = list(range(n_classes))
    n = len(yt)
    point_a = float(f1_score(yt, pred_a, labels=classes, average="macro", zero_division=0))
    point_b = float(f1_score(yt, pred_b, labels=classes, average="macro", zero_division=0))
    point_diff = point_a - point_b

    # Sample-level bootstrap
    idx = rng.integers(0, n, size=(n_boot, n))
    w = np.zeros((n_boot, n), dtype=np.uint16)
    for b in range(n_boot):
        w[b] = np.bincount(idx[b], minlength=n)
    diffs = _weighted_macro_f1_batch(yt, pred_a, w, classes) - _weighted_macro_f1_batch(yt, pred_b, w, classes)
    lo, hi = np.percentile(diffs, [2.5, 97.5])

    out = {
        "point_a": round(point_a, 5),
        "point_b": round(point_b, 5),
        "diff_a_minus_b": round(point_diff, 5),
        "sample_ci95_low": round(float(lo), 5),
        "sample_ci95_high": round(float(hi), 5),
        "sample_excludes_zero": bool(lo > 0 or hi < 0),
        "bootstrap_n": n_boot,
    }

    if cells is not None and len(cells) == n:
        uniq = np.unique(cells)
        cell_to_idx = {c: np.where(cells == c)[0] for c in uniq}
        n_cells = len(uniq)
        cw = np.zeros((n_boot, n), dtype=np.uint16)
        c_draws = rng.integers(0, n_cells, size=(n_boot, n_cells))
        for b in range(n_boot):
            counts = np.bincount(c_draws[b], minlength=n_cells)
            for ci, cnt in enumerate(counts):
                if cnt:
                    cw[b, cell_to_idx[uniq[ci]]] = cnt
        c_diffs = _weighted_macro_f1_batch(yt, pred_a, cw, classes) - _weighted_macro_f1_batch(yt, pred_b, cw, classes)
        clo, chi = np.percentile(c_diffs, [2.5, 97.5])
        out.update({
            "n_cells": int(n_cells),
            "cell_ci95_low": round(float(clo), 5),
            "cell_ci95_high": round(float(chi), 5),
            "cell_excludes_zero": bool(clo > 0 or chi < 0),
        })

    return out


def evaluate_models(
    model_specs: list,
    cache_path: Path = ROOT / "data" / "processed" / "cache_seed42_cell1.npz",
    split_name: str = "val",
    scenarios: Optional[list] = None,
    mask_seed: int = 1234,
    batch_size: int = 512,
    out_dir: Optional[Path] = None,
    allow_test: bool = False,
    n_boot: int = 1000,
) -> dict:
    """Evaluate a list of model specs (`[{id, arch, pt_path, json_path}]`) identically."""
    if split_name == "test" and not allow_test:
        raise ValueError("TEST LOCK: pass allow_test=True explicitly to evaluate on locked test split.")

    scenarios = scenarios or ALL_SCENARIOS
    cache_p = Path(cache_path)
    if not cache_p.is_file():
        raise FileNotFoundError(f"Processed cache not found: {cache_p}")

    z = load_cache(str(cache_p))
    Xn = normalize(z["X"], z["mean"], z["std"])
    y, split = z["y"].astype(np.int64), z["split"]
    sel = split == split_name
    X, yt = Xn[sel], y[sel]
    cells = z["cell"][sel] if "cell" in z else None
    classes = [str(c) for c in z["classes"]] if "classes" in z else [f"class_{i}" for i in range(int(y.max()) + 1)]
    class_ids = list(range(len(classes)))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    per_class = []
    confusion = {}
    preds_store = {}
    checkpoint_hashes = {}

    for spec in model_specs:
        pt_p = Path(spec["pt_path"])
        json_p = Path(spec["json_path"]) if spec.get("json_path") else None
        meta = json.loads(json_p.read_text(encoding="utf-8")) if json_p and json_p.is_file() else {}
        state = torch.load(pt_p, map_location=dev, weights_only=True)
        model = build_model_from_meta(spec["arch"], meta=meta, state_dict=state, n_classes=len(classes)).to(dev)
        model.load_state_dict(state, strict=True)
        model.eval()
        checkpoint_hashes[spec["id"]] = _sha256(pt_p)

        base_f1 = None
        for scen in scenarios:
            masks = make_scenario_masks(len(yt), scen, seed=mask_seed)
            Xm = apply_mask(X, masks)
            parts = []
            with torch.no_grad():
                for start in range(0, len(Xm), batch_size):
                    xb = torch.from_numpy(Xm[start : start + batch_size]).to(dev)
                    mb = torch.from_numpy(masks[start : start + batch_size]).to(dev)
                    logits = model(xb, mb)
                    if not torch.isfinite(logits).all():
                        raise RuntimeError(f"Non-finite logits for {spec['id']} on {scen}")
                    parts.append(logits.argmax(1).cpu().numpy())
            yp = np.concatenate(parts)
            preds_store[(spec["id"], scen)] = yp

            macro_f1 = float(f1_score(yt, yp, labels=class_ids, average="macro", zero_division=0))
            if scen == "complete" or (base_f1 is None and scen == "random_0.0"):
                base_f1 = macro_f1
            degradation = (base_f1 - macro_f1) if base_f1 is not None else 0.0

            rows.append({
                "model_id": spec["id"],
                "arch": spec["arch"],
                "split": split_name,
                "condition": scen,
                "accuracy": round(float(accuracy_score(yt, yp)), 5),
                "balanced_accuracy": round(float(balanced_accuracy_score(yt, yp)), 5),
                "precision_macro": round(float(precision_score(yt, yp, labels=class_ids, average="macro", zero_division=0)), 5),
                "recall_macro": round(float(recall_score(yt, yp, labels=class_ids, average="macro", zero_division=0)), 5),
                "macro_f1": round(macro_f1, 5),
                "weighted_f1": round(float(f1_score(yt, yp, labels=class_ids, average="weighted", zero_division=0)), 5),
                "degradation_from_complete": round(float(degradation), 5),
                "n": int(len(yt)),
            })

            f1_each = f1_score(yt, yp, labels=class_ids, average=None, zero_division=0)
            for ci, val in enumerate(f1_each):
                per_class.append({
                    "model_id": spec["id"],
                    "condition": scen,
                    "class_id": ci,
                    "class_name": classes[ci],
                    "f1": round(float(val), 5),
                })

            if scen in ("complete", "random_0.0", "random_0.5", "block_0.5", "no_s1_0.0", "no_s2_0.0"):
                confusion[f"{spec['id']}__{scen}"] = confusion_matrix(yt, yp, labels=class_ids).tolist()

    # Paired bootstrap comparison between MA and Concat if both are present
    comparisons = []
    ma_ids = [s["id"] for s in model_specs if s["arch"].startswith("ma")]
    concat_ids = [s["id"] for s in model_specs if s["arch"] == "concat"]
    if ma_ids and concat_ids:
        a_id, b_id = ma_ids[0], concat_ids[0]
        for scen in scenarios:
            ci = paired_bootstrap(
                yt, preds_store[(a_id, scen)], preds_store[(b_id, scen)],
                n_classes=len(classes), cells=cells, n_boot=n_boot,
            )
            comparisons.append({"condition": scen, "model_a": a_id, "model_b": b_id, **ci})

    eval_result = {
        "eval_id": f"eval_{split_name}_{time.strftime('%Y%m%d_%H%M%S')}",
        "split": split_name,
        "n_samples": int(len(yt)),
        "mask_seed": mask_seed,
        "classes": classes,
        "scenarios": scenarios,
        "checkpoint_sha256": checkpoint_hashes,
        "metrics": rows,
        "per_class_f1": per_class,
        "confusion_matrices": confusion,
        "paired_comparisons": comparisons,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    if out_dir is not None:
        out_p = Path(out_dir) / eval_result["eval_id"]
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "evaluation_result.json").write_text(json.dumps(eval_result, indent=2), encoding="utf-8")
        if rows:
            with open(out_p / "metrics.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        if comparisons:
            with open(out_p / "paired_bootstrap.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(comparisons[0].keys()))
                w.writeheader()
                w.writerows(comparisons)
        eval_result["output_dir"] = str(out_p)

    return eval_result


def main():
    ap = argparse.ArgumentParser(description="Run comprehensive multi-scenario evaluation.")
    ap.add_argument("--cache", default=str(ROOT / "data" / "processed" / "cache_seed42_cell1.npz"))
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--mask-seed", type=int, default=1234)
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    ckpt_dir = ROOT / "checkpoints"
    specs = []
    for stem, arch in [
        ("s2only_seed42", "s2only"),
        ("concat_seed42", "concat"),
        ("concat_d76_seed42", "concat"),
        ("ma_seed42", "ma"),
    ]:
        pt = ckpt_dir / f"{stem}.pt"
        if pt.is_file():
            specs.append({
                "id": stem,
                "arch": arch,
                "pt_path": str(pt),
                "json_path": str(ckpt_dir / f"{stem}.json"),
            })

    res = evaluate_models(
        specs,
        cache_path=Path(args.cache),
        split_name=args.split,
        mask_seed=args.mask_seed,
        out_dir=Path(args.out),
        allow_test=args.allow_test,
        n_boot=args.n_boot,
    )
    print(f"Evaluation complete: {res['eval_id']} -> {res.get('output_dir')}")


if __name__ == "__main__":
    main()
