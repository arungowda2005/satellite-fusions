"""Reproducible PyTorch training pipeline with live callbacks, safe cancellation,
checkpoint recovery, versioned experiment outputs, and optional local MLflow logging."""

import argparse
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data import apply_mask, load_cache, make_masks, make_scenario_masks, normalize
from src.mlflow_utils import LocalExperimentTracker
from src.models import MODEL_REGISTRY, build_model

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / "data" / "processed" / "cache_seed42_cell1.npz"
DEFAULT_OUT = ROOT / "experiments"

EVAL_SCENARIOS = [
    "random_0.0",
    "random_0.3",
    "random_0.5",
    "random_0.7",
    "block_0.5",
    "no_s1_0.0",
    "no_s2_0.0",
    "partial_s1_0.5",
    "partial_s2_0.5",
    "dual_burst_3",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_metrics(yt, yp, n_classes=10):
    labels = list(range(n_classes))
    return {
        "acc": float(accuracy_score(yt, yp)),
        "bal_acc": float(balanced_accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(yt, yp, labels=labels, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(yt, yp, labels=labels, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(yt, yp, labels=labels, average="macro", zero_division=0)),
    }


def train_model(
    model_name: str,
    cache_path: str = str(DEFAULT_CACHE),
    out_dir: str = str(DEFAULT_OUT),
    experiment_id: Optional[str] = None,
    seed: int = 42,
    d: int = 64,
    epochs: int = 40,
    batch_size: int = 256,
    optimizer_name: str = "adamw",
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    label_smoothing: float = 0.05,
    grad_clip: float = 1.0,
    max_rate: float = 0.5,
    moddrop: float = 0.1,
    block_prob: float = 0.0,
    patience: int = 8,
    val_mask_seed: int = 1234,
    sel_condition: str = "random_0.3",
    variant: str = "",
    device_preference: str = "auto",
    resume_checkpoint: Optional[str] = None,
    use_class_weights: bool = True,
    stop_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[dict], None]] = None,
    dataset_override: Optional[dict] = None,
) -> dict:
    """Train one model architecture reproducibly and save versioned checkpoint + metadata.

    `dataset_override` is reserved for automated unit/integration tests so tests can exercise
    the full training loop without modifying production data pipelines.
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {sorted(MODEL_REGISTRY)}")

    if device_preference == "cuda" and torch.cuda.is_available():
        dev = "cuda"
    elif device_preference == "cpu":
        dev = "cpu"
    else:
        dev = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(seed)
    np.random.seed(seed)
    if dev == "cuda":
        torch.cuda.manual_seed_all(seed)

    start_time = time.time()

    if dataset_override is not None:
        z = dataset_override
    else:
        cache_p = Path(cache_path)
        if not cache_p.is_file():
            raise FileNotFoundError(
                f"Processed cache not found: {cache_p}. Download and preprocess CropHarvest first."
            )
        z = load_cache(str(cache_p))

    Xn = normalize(z["X"], z["mean"], z["std"])
    y, split = z["y"], z["split"]
    classes = [str(c) for c in z["classes"]] if "classes" in z else [f"class_{i}" for i in range(int(y.max()) + 1)]
    n_classes = len(classes)

    tr, va = split == "train", split == "val"  # Test split is NEVER touched during training!
    if not tr.any() or not va.any():
        raise ValueError("Cache must contain non-empty 'train' and 'val' splits.")

    Xtr = torch.from_numpy(Xn[tr]).to(dev)
    ytr = torch.from_numpy(y[tr].astype(np.int64)).to(dev)
    Xva_n = Xn[va]
    yva = y[va].astype(np.int64)

    if use_class_weights:
        counts = np.bincount(y[tr], minlength=n_classes).astype(np.float32)
        counts = np.maximum(counts, 1.0)
        w = torch.tensor(len(ytr) / (n_classes * counts), dtype=torch.float32, device=dev)
        crit = nn.CrossEntropyLoss(weight=w, label_smoothing=label_smoothing)
    else:
        crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    model = build_model(model_name, n_classes=n_classes, d=d).to(dev)
    n_params = int(sum(p.numel() for p in model.parameters()))
    opt_key = optimizer_name.lower()
    if opt_key == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif opt_key == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    if resume_checkpoint and Path(resume_checkpoint).is_file():
        saved = torch.load(resume_checkpoint, map_location=dev, weights_only=True)
        model.load_state_dict(saved, strict=True)

    exp_id = experiment_id or f"{model_name}{variant}_d{d}_seed{seed}_{time.strftime('%Y%m%d_%H%M%S')}"
    exp_dir = Path(out_dir) / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = exp_dir / f"{model_name}_seed{seed}.pt"
    meta_path = exp_dir / f"{model_name}_seed{seed}.json"

    config_dict = {
        "model": model_name,
        "d": d,
        "seed": seed,
        "epochs": epochs,
        "batch": batch_size,
        "optimizer": optimizer_name,
        "lr": lr,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "grad_clip": grad_clip,
        "max_rate": max_rate,
        "moddrop": moddrop,
        "block_prob": block_prob,
        "patience": patience,
        "val_mask_seed": val_mask_seed,
        "sel_condition": sel_condition,
        "variant": variant,
        "cache": str(cache_path),
        "out": str(exp_dir),
        "use_class_weights": use_class_weights,
    }

    tracker = LocalExperimentTracker()
    mlflow_run_id = tracker.start(exp_id, config_dict)

    def _apply_mask_t(x_t, m_t):
        out = x_t.clone()
        out[:, :, 0:2] *= m_t[:, :, 0:1]
        out[:, :, 2:13] *= m_t[:, :, 1:2]
        return out

    @torch.no_grad()
    def _eval_batch(Xnp, M):
        model.eval()
        Xm = torch.from_numpy(apply_mask(Xnp, M)).to(dev)
        Mt = torch.from_numpy(M).to(dev)
        logits_parts = []
        val_losses = []
        for start in range(0, len(Xm), 1024):
            xb = Xm[start : start + 1024]
            mb = Mt[start : start + 1024]
            logits = model(xb, mb)
            logits_parts.append(logits.cpu())
        all_logits = torch.cat(logits_parts, dim=0)
        v_loss = float(nn.CrossEntropyLoss()(all_logits, torch.from_numpy(yva)).item())
        yp = all_logits.argmax(1).numpy()
        return yp, v_loss

    sel_masks = make_scenario_masks(len(yva), sel_condition, seed=val_mask_seed)

    best_score, best_ep, best_state, bad = -1.0, -1, None, 0
    history = []
    status = "completed"

    for ep in range(epochs):
        if stop_event is not None and stop_event.is_set():
            status = "stopped"
            break

        ep_t0 = time.time()
        model.train()
        g = torch.Generator(device=dev).manual_seed(seed * 1000 + ep)
        perm = torch.randperm(len(ytr), device=dev, generator=g)
        batch_losses = []
        tr_correct = 0
        tr_total = 0

        for i in range(0, len(perm), batch_size):
            if stop_event is not None and stop_event.is_set():
                status = "stopped"
                break
            idx = perm[i : i + batch_size]
            xb, yb = Xtr[idx], ytr[idx]
            B = xb.shape[0]
            rate = torch.rand(B, 1, 1, device=dev, generator=g) * max_rate
            mb = torch.rand(B, 12, 2, device=dev, generator=g) >= rate

            # Optional contiguous S2 block-mask augmentation
            if block_prob > 0.0:
                use_blk = torch.rand(B, device=dev, generator=g) < block_prob
                blk_indices = torch.nonzero(use_blk, as_tuple=False).flatten()
                for bi in blk_indices.tolist():
                    length = int(torch.randint(1, 7, (1,), device=dev, generator=g).item())
                    start_t = int(torch.randint(0, 12 - length + 1, (1,), device=dev, generator=g).item())
                    mb[bi, start_t : start_t + length, 1] = False

            # Modality dropout (never drop both modalities simultaneously)
            if moddrop > 0.0:
                d1 = torch.rand(B, device=dev, generator=g) < moddrop
                d2 = (torch.rand(B, device=dev, generator=g) < moddrop) & ~d1
                mb[d1, :, 0] = False
                mb[d2, :, 1] = False

            logits_b = model(_apply_mask_t(xb, mb), mb)
            loss = crit(logits_b, yb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            batch_losses.append(float(loss.item()))
            tr_correct += int((logits_b.argmax(1) == yb).sum().item())
            tr_total += int(yb.shape[0])

        if status == "stopped":
            break

        current_lr = float(opt.param_groups[0]["lr"])
        sched.step()

        train_loss = float(np.mean(batch_losses)) if batch_losses else 0.0
        train_acc = float(tr_correct / max(tr_total, 1))
        yp_val, val_loss = _eval_batch(Xva_n, sel_masks)
        vm = _compute_metrics(yva, yp_val, n_classes=n_classes)

        improved = vm["macro_f1"] > best_score
        if improved:
            best_score = vm["macro_f1"]
            best_ep = ep
            bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1

        elapsed_total = time.time() - start_time
        avg_ep_s = elapsed_total / max(ep + 1, 1)
        eta_s = round(avg_ep_s * max(epochs - (ep + 1), 0), 1)

        ep_record = {
            "epoch": ep,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(vm["acc"], 5),
            "val_bal_acc": round(vm["bal_acc"], 5),
            "val_macro_f1": round(vm["macro_f1"], 5),
            "val_weighted_f1": round(vm["weighted_f1"], 5),
            "lr": round(current_lr, 7),
            "best_epoch": best_ep,
            "improved": improved,
            "duration_s": round(time.time() - ep_t0, 3),
            "eta_s": eta_s,
        }
        history.append(ep_record)
        tracker.log_metrics(
            {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_acc": vm["acc"],
                "val_bal_acc": vm["bal_acc"],
                "val_macro_f1": vm["macro_f1"],
                "val_weighted_f1": vm["weighted_f1"],
                "lr": current_lr,
            },
            step=ep,
        )

        if progress_cb:
            progress_cb({
                "event": "epoch",
                "experiment_id": exp_id,
                "status": "running",
                "epoch": ep + 1,
                "total_epochs": epochs,
                "progress_pct": round((ep + 1) * 100.0 / max(epochs, 1), 1),
                "metrics": ep_record,
                "best_val_macro_f1": round(best_score, 5),
                "best_epoch": best_ep,
                "elapsed_s": round(time.time() - start_time, 2),
                "device": dev,
            })

        if bad >= patience:
            break

    # Restore best state and save checkpoint cleanly
    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, ckpt_path)
    else:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.save(best_state, ckpt_path)

    # Full validation grid evaluation (never touches test split!)
    val_grid = {}
    conf_matrix = None
    for scen in EVAL_SCENARIOS:
        M = make_scenario_masks(len(yva), scen, seed=val_mask_seed)
        yp, _ = _eval_batch(Xva_n, M)
        val_grid[scen] = _compute_metrics(yva, yp, n_classes=n_classes)
        if scen == "random_0.0":
            conf_matrix = confusion_matrix(yva, yp, labels=list(range(n_classes))).tolist()

    duration_s = round(time.time() - start_time, 2)
    result = {
        "experiment_id": exp_id,
        "mlflow_run_id": mlflow_run_id,
        "status": status,
        "args": config_dict,
        "classes": classes,
        "params": n_params,
        "best_epoch": int(best_ep),
        "best_val_macro_f1": float(best_score),
        "epochs_completed": len(history),
        "duration_s": duration_s,
        "device": dev,
        "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
        "torch": torch.__version__,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": _sha256(ckpt_path),
        "history": history,
        "val": val_grid,
        "confusion_matrix_random_0": conf_matrix,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    tracker.log_artifact(ckpt_path)
    tracker.end(
        status="FINISHED" if status == "completed" else "KILLED",
        summary_path=meta_path,
        summary=result,
    )
    return result


def main():
    ap = argparse.ArgumentParser(description="Train a missing-aware satellite fusion model.")
    ap.add_argument("--model", required=True, choices=sorted(MODEL_REGISTRY.keys()))
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--max_rate", type=float, default=0.5)
    ap.add_argument("--moddrop", type=float, default=0.1)
    ap.add_argument("--block_prob", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--experiment-id", default=None)
    ap.add_argument("--variant", default="")
    ap.add_argument("--val_mask_seed", type=int, default=1234)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    def _log(ev):
        m = ev["metrics"]
        print(
            f"ep {m['epoch']:02d}/{ev['total_epochs']:02d} "
            f"tr_loss={m['train_loss']:.4f} val_loss={m['val_loss']:.4f} "
            f"val_f1={m['val_macro_f1']:.4f} acc={m['val_acc']:.4f}"
        )

    res = train_model(
        model_name=args.model,
        cache_path=args.cache,
        out_dir=args.out,
        experiment_id=args.experiment_id,
        seed=args.seed,
        d=args.d,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_rate=args.max_rate,
        moddrop=args.moddrop,
        block_prob=args.block_prob,
        patience=args.patience,
        val_mask_seed=args.val_mask_seed,
        variant=args.variant,
        device_preference=args.device,
        resume_checkpoint=args.resume,
        progress_cb=_log,
    )
    print(f"\nSaved {res['experiment_id']} | params={res['params']} | best_ep={res['best_epoch']} | best_f1={res['best_val_macro_f1']:.4f}")
    print("Checkpoint:", res["checkpoint_path"])


if __name__ == "__main__":
    main()
