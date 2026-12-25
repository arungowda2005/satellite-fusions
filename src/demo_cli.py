"""Corrected CLI demonstration script (applies normalization, masking, and dynamic d)."""

import json
from pathlib import Path
import numpy as np
import torch

from src.data import apply_mask, load_cache, make_masks, normalize
from src.models import build_model_from_meta

CACHE = Path("data/processed/cache_seed42_cell1.npz")
CKPT_DIR = Path("checkpoints")
SPECS = {
    "S2-only": ("s2only_seed42", "s2only"),
    "Concat": ("concat_seed42", "concat"),
    "Concat-d76": ("concat_d76_seed42", "concat"),
    "MA": ("ma_seed42", "ma"),
}


def main():
    if not CACHE.is_file():
        raise SystemExit(
            f"Processed cache not found at {CACHE}. "
            "Run `python -m src.download_data --extract` and `python -m src.build_cache` first."
        )

    cache = load_cache(str(CACHE))
    classes = (
        [str(c) for c in cache["classes"]]
        if "classes" in cache and cache["classes"] is not None
        else [f"class_{i}" for i in range(10)]
    )

    models = {}
    for label, (stem, arch) in SPECS.items():
        pt_path = CKPT_DIR / f"{stem}.pt"
        json_path = CKPT_DIR / f"{stem}.json"
        if not pt_path.exists():
            print(f"[skip {label}] missing {pt_path}")
            continue
        meta = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
        state = torch.load(pt_path, map_location="cpu", weights_only=True)
        model = build_model_from_meta(arch, meta=meta, state_dict=state)
        model.load_state_dict(state, strict=True)
        model.eval()
        models[label] = model

    val_indices = np.where(cache["split"] == "val")[0]
    k = int(val_indices[0])
    # FIX: Normalize with training-only mean & std before masking and inference.
    x_norm = normalize(cache["X"][k : k + 1], cache["mean"], cache["std"])
    y = int(cache["y"][k])
    print("True class:", classes[y], f"(val sample index {k})")

    scenarios = [
        ("full", np.ones((1, 12, 2), dtype=bool)),
        ("no S1", make_masks(1, "no_s1", 0.0, 0)),
        ("no S2", make_masks(1, "no_s2", 0.0, 0)),
        ("block 0.5", make_masks(1, "block", 0.5, 1234)),
    ]

    for name, mask_arr in scenarios:
        # FIX: Apply availability mask BEFORE passing to models so baselines cannot leak masked inputs.
        x_masked = torch.from_numpy(apply_mask(x_norm, mask_arr))
        mask_t = torch.from_numpy(np.asarray(mask_arr, dtype=bool))
        row = {}
        with torch.no_grad():
            for label, model in models.items():
                logits = model(x_masked, mask_t)
                probs = torch.softmax(logits, dim=-1).squeeze(0)
                idx = int(probs.argmax())
                row[label] = (classes[idx], round(float(probs[idx]), 3))
        print(f"{name:10s}", row)


if __name__ == "__main__":
    main()
