import json
from pathlib import Path
import numpy as np
import torch

from src.data import load_cache, make_masks
from src.models import build_model

CACHE = Path("data/processed/cache_seed42_cell1.npz")
CKPT_DIR = Path("checkpoints")
SPECS = {
    "S2-only": ("s2only_seed42", "s2only"),
    "Concat": ("concat_seed42", "concat"),
    "MA": ("ma_seed42", "ma"),
}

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
    cfg = meta.get("model_config") or meta.get("config") or meta
    try:
        model = build_model(arch, **cfg) if isinstance(cfg, dict) and cfg else build_model(arch)
    except TypeError:
        model = build_model(arch)
    state = torch.load(pt_path, map_location="cpu")
    if isinstance(state, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    model.load_state_dict(state)
    model.eval()
    models[label] = model

val_indices = np.where(cache["split"] == "val")[0]
k = int(val_indices[0])
x = torch.tensor(cache["X"][k], dtype=torch.float32).unsqueeze(0)
y = int(cache["y"][k])
print("true:", classes[y])

scenarios = [
    ("full", np.ones((1, 12, 2), dtype=bool)),
    ("no S1", make_masks(1, "no_s1", 0.0, 0)),
    ("no S2", make_masks(1, "no_s2", 0.0, 0)),
    ("block 0.5", make_masks(1, "block", 0.5, 1234)),
]

for name, mask_arr in scenarios:
    mask = torch.tensor(np.asarray(mask_arr), dtype=torch.bool)
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    row = {}
    with torch.no_grad():
        for label, model in models.items():
            try:
                logits = model(x, mask)
            except TypeError:
                logits = model(x)
            probs = torch.softmax(logits, dim=-1).squeeze(0)
            idx = int(probs.argmax())
            row[label] = (classes[idx], round(float(probs[idx]), 2))
    print(f"{name:10s}", row)