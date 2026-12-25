
import argparse, json, hashlib, time, sys
from pathlib import Path

# Ensure repository root is on Python import path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
)
from src.data import load_cache, normalize, make_masks, apply_mask
from src.models import build_model

CLASSES = list(range(10))
SEEDS = [42, 43, 44, 45, 46]
MODELS = ["ma", "concat"]
CONDITIONS = [
    ("random", 0.0), ("random", 0.3), ("random", 0.5),
    ("random", 0.7), ("block", 0.5), ("no_s1", 0.0), ("no_s2", 0.0)
]

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--mask-seed", type=int, default=5678)
    ap.add_argument("--project-dir", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--cache", default=None)
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    if args.split == "test" and not args.allow_test:
        raise SystemExit(
            "TEST LOCK: pass --allow-test only after evaluator/protocol audit."
        )

    project = Path(args.project_dir)
    cache_path = Path(args.cache) if args.cache else project / "data/processed/cache_seed42_cell1.npz"
    runs = Path(args.runs_dir) if args.runs_dir else project / "checkpoints"
    output = Path(args.out_dir) if args.out_dir else project / f"results/final_evaluation_{args.split}"
    output.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    z = load_cache(str(cache_path))
    Xn = normalize(z["X"], z["mean"], z["std"])
    y, split = z["y"], z["split"]
    selected = split == args.split
    X, yt = Xn[selected], y[selected]

    print("Split:", args.split)
    print("Samples:", len(yt))
    print("Device:", device)
    print("Test predictions:", args.split == "test")

    per_seed = []
    per_class = []
    confusion = {}
    checkpoint_hashes = {}

    for model_name in MODELS:
        for seed in SEEDS:
            ckpt = runs/f"{model_name}_seed{seed}.pt"
            if not ckpt.exists():
                raise FileNotFoundError(ckpt)

            checkpoint_hashes[f"{model_name}_seed{seed}"] = sha256(ckpt)

            model = build_model(model_name).to(device)
            state = torch.load(ckpt, map_location=device, weights_only=True)
            model.load_state_dict(state, strict=True)
            model.eval()
            del state

            for kind, rate in CONDITIONS:
                masks = make_masks(len(yt), kind, rate, args.mask_seed)
                Xm = apply_mask(X, masks)
                pred_parts = []

                with torch.no_grad():
                    for start in range(0, len(Xm), args.batch_size):
                        end = min(start+args.batch_size, len(Xm))
                        xb = torch.from_numpy(Xm[start:end]).to(device)
                        mb = torch.from_numpy(masks[start:end]).to(device)
                        logits = model(xb, mb)

                        if logits.shape != (len(xb), 10):
                            raise RuntimeError(
                                f"Unexpected logits shape: {logits.shape}"
                            )
                        if not torch.isfinite(logits).all():
                            raise RuntimeError("Non-finite logits detected")

                        pred_parts.append(logits.argmax(1).cpu().numpy())

                yp = np.concatenate(pred_parts)
                cond = f"{kind}_{rate}"

                row = {
                    "split": args.split,
                    "model": model_name,
                    "seed": seed,
                    "condition": cond,
                    "accuracy": float(accuracy_score(yt, yp)),
                    "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
                    "macro_f1": float(f1_score(
                        yt, yp, average="macro", zero_division=0
                    )),
                    "n": int(len(yt))
                }
                per_seed.append(row)

                f1_each = f1_score(
                    yt, yp, labels=CLASSES, average=None, zero_division=0
                )
                for c, value in enumerate(f1_each):
                    per_class.append({
                        "split": args.split,
                        "model": model_name,
                        "seed": seed,
                        "condition": cond,
                        "class": c,
                        "f1": float(value)
                    })

                if cond in ["random_0.0", "random_0.5"]:
                    confusion[f"{model_name}_seed{seed}_{cond}"] = (
                        confusion_matrix(yt, yp, labels=CLASSES).tolist()
                    )

                print(
                    model_name, seed, cond,
                    f"Acc={row['accuracy']:.4f}",
                    f"BalAcc={row['balanced_accuracy']:.4f}",
                    f"MacroF1={row['macro_f1']:.4f}"
                )

            del model
            if device == "cuda":
                torch.cuda.empty_cache()

    # Per-seed metrics
    import csv
    def write_csv(path, rows):
        if not rows:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(output/"per_seed_metrics.csv", per_seed)
    write_csv(output/"per_class_f1.csv", per_class)

    # Mean/std across seeds for each model-condition-metric
    summary = []
    for model_name in MODELS:
        for kind, rate in CONDITIONS:
            cond = f"{kind}_{rate}"
            subset = [r for r in per_seed
                      if r["model"] == model_name and r["condition"] == cond]
            for metric in ["accuracy", "balanced_accuracy", "macro_f1"]:
                values = np.array([r[metric] for r in subset], dtype=float)
                summary.append({
                    "split": args.split,
                    "model": model_name,
                    "condition": cond,
                    "metric": metric,
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1))
                })
    write_csv(output/"summary_mean_std.csv", summary)

    with open(output/"confusion_matrices.json", "w") as f:
        json.dump(confusion, f, indent=2)

    metadata = {
        "split": args.split,
        "test_predictions_generated": args.split == "test",
        "n_samples": int(len(yt)),
        "models": MODELS,
        "seeds": SEEDS,
        "conditions": [f"{k}_{r}" for k, r in CONDITIONS],
        "mask_seed": args.mask_seed,
        "batch_size": args.batch_size,
        "device": device,
        "checkpoint_sha256": checkpoint_hashes,
        "cache_sha256": sha256(cache_path),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "protocol": str(project/"TEST_PROTOCOL.md")
    }
    with open(output/"evaluation_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nEVALUATION COMPLETE")
    print("Output:", output)
    print("Metrics rows:", len(per_seed))
    print("Per-class rows:", len(per_class))
    print("Test predictions generated:", args.split == "test")

if __name__ == "__main__":
    main()
