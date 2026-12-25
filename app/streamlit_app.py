"""Legacy Streamlit prototype (fixed normalization & masking bugs).

NOTE: Replaced by the full React + FastAPI platform in `frontend/` and `backend/`.
"""

import json
from pathlib import Path
import numpy as np
import streamlit as st
import torch

from src.data import apply_mask, load_cache, make_masks, normalize
from src.models import build_model_from_meta

st.set_page_config(page_title="Satellite Fusion Demo (Legacy)", layout="wide")
st.warning("Legacy Streamlit demo. For the full platform, launch the FastAPI backend and React frontend.")
st.title("Satellite Fusion Missingness Demo")
st.caption("Monthly features, not raw satellite imagery.")

CACHE_PATH = Path("data/processed/cache_seed42_cell1.npz")
CKPT_DIR = Path("checkpoints")
SPECS = {
    "S2-only": ("s2only_seed42", "s2only"),
    "Concat": ("concat_seed42", "concat"),
    "Concat-d76": ("concat_d76_seed42", "concat"),
    "MA": ("ma_seed42", "ma"),
}


@st.cache_data
def get_cache(path_str: str):
    data = load_cache(path_str)
    classes = (
        [str(c) for c in data["classes"]]
        if "classes" in data and data["classes"] is not None
        else [f"class_{i}" for i in range(10)]
    )
    X_norm = normalize(data["X"], data["mean"], data["std"])
    return X_norm, data["y"], data["split"], classes


@st.cache_resource
def load_models():
    loaded = {}
    for label, (stem, arch) in SPECS.items():
        pt_path = CKPT_DIR / f"{stem}.pt"
        json_path = CKPT_DIR / f"{stem}.json"
        if not pt_path.exists():
            continue
        meta = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
        state = torch.load(pt_path, map_location="cpu", weights_only=True)
        model = build_model_from_meta(arch, meta=meta, state_dict=state)
        model.load_state_dict(state, strict=True)
        model.eval()
        loaded[label] = model
    return loaded


if not CACHE_PATH.is_file():
    st.error(f"Cache not found at `{CACHE_PATH}`. Run `python -m src.download_data --extract` and `python -m src.build_cache` first.")
    st.stop()

X_all, y_all, split_all, classes = get_cache(str(CACHE_PATH))
models = load_models()

val_idx = np.where(split_all == "val")[0]
sample_pos = st.selectbox("Validation sample index", options=list(range(len(val_idx))), index=0)
k = int(val_idx[sample_pos])
x_np = X_all[k]
y_true = int(y_all[k])
st.write(f"**True class:** `{classes[y_true]}` (sample `{k}`)")

mode = st.selectbox("Missingness scenario", ["normal", "no S1", "no S2", "block gap", "manual mask"])
if mode == "normal":
    mask_np = np.ones((12, 2), dtype=bool)
elif mode == "no S1":
    mask_np = make_masks(1, "no_s1", 0.0, 0)[0]
elif mode == "no S2":
    mask_np = make_masks(1, "no_s2", 0.0, 0)[0]
elif mode == "block gap":
    mask_np = make_masks(1, "block", 0.5, 1234)[0]
else:
    mask_np = np.zeros((12, 2), dtype=bool)
    cols = st.columns(2)
    with cols[0]:
        s1_steps = st.multiselect("Active S1 steps (0-11)", list(range(12)), default=list(range(12)))
    with cols[1]:
        s2_steps = st.multiselect("Active S2 steps (0-11)", list(range(12)), default=list(range(12)))
    if s1_steps:
        mask_np[s1_steps, 0] = True
    if s2_steps:
        mask_np[s2_steps, 1] = True

# Always mask normalized inputs before forwarding so baselines cannot leak masked bands.
x_masked = apply_mask(x_np[None, :, :], mask_np[None, :, :])
x_t = torch.from_numpy(x_masked)
mask_t = torch.from_numpy(mask_np[None, :, :].astype(bool))

results = {}
with torch.no_grad():
    for label, model in models.items():
        probs = torch.softmax(model(x_t, mask_t), dim=-1).squeeze(0)
        idx = int(probs.argmax())
        results[label] = {"prediction": classes[idx], "confidence": round(float(probs[idx]), 4)}

st.subheader("Model Predictions (normalized & masked)")
st.json(results)
