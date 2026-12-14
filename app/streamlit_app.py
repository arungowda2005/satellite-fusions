import json
from pathlib import Path
import numpy as np
import streamlit as st
import torch

from src.data import apply_mask, load_cache, make_masks
from src.models import build_model

st.set_page_config(page_title="Satellite Fusion Demo", layout="wide")
st.title("Satellite Fusion Missingness Demo")
st.caption("Monthly features, not satellite imagery.")

CACHE_PATH = Path("data/processed/cache_seed42_cell1.npz")
CKPT_DIR = Path("checkpoints")
SPECS = {
    "S2-only": ("s2only_seed42", "s2only"),
    "Concat": ("concat_seed42", "concat"),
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
    return data["X"], data["y"], data["split"], classes


@st.cache_resource
def load_models():
    loaded = {}
    for label, (stem, arch) in SPECS.items():
        pt_path = CKPT_DIR / f"{stem}.pt"
        json_path = CKPT_DIR / f"{stem}.json"
        if not pt_path.exists():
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
        loaded[label] = model
    return loaded


X_all, y_all, split_all, classes = get_cache(str(CACHE_PATH))
models = load_models()

val_idx = np.where(split_all == "val")[0]
sample_pos = st.selectbox("Validation sample index", options=list(range(len(val_idx))), index=0, key="sample_sel")
k = int(val_idx[sample_pos])
x_np = X_all[k]
y_true = int(y_all[k])
st.write(f"**True class:** `{classes[y_true]}` (sample `{k}`)")

mode = st.selectbox(
    "Missingness scenario",
    ["normal", "no S1", "no S2", "block gap", "manual mask"],
    key="mode_sel",
)

if mode == "normal":
    mask_np = np.ones((12, 2), dtype=bool)
elif mode == "no S1":
    mask_np = np.asarray(make_masks(1, "no_s1", 0.0, 0))[0]
elif mode == "no S2":
    mask_np = np.asarray(make_masks(1, "no_s2", 0.0, 0))[0]
elif mode == "block gap":
    mask_np = np.asarray(make_masks(1, "block", 0.5, 1234))[0]
else:
    mask_np = np.ones((12, 2), dtype=bool)
    cols = st.columns(2)
    with cols[0]:
        s1_steps = st.multiselect("Active S1 steps (0-11)", list(range(12)), default=list(range(12)), key="s1_ms")
    with cols[1]:
        s2_steps = st.multiselect("Active S2 steps (0-11)", list(range(12)), default=list(range(12)), key="s2_ms")
    mask_np[:, 0] = False
    mask_np[:, 1] = False
    if s1_steps:
        mask_np[s1_steps, 0] = True
    if s2_steps:
        mask_np[s2_steps, 1] = True

mask_np = np.asarray(mask_np, dtype=bool)
if mask_np.ndim == 3:
    mask_np = mask_np[0]

with st.expander("Provenance & Mask Details"):
    st.write("Cache:", str(CACHE_PATH), "| Shape:", x_np.shape)
    st.write("Availability mask (12 steps x [S1, S2]):")
    st.dataframe(mask_np.astype(int), use_container_width=True)

x_t = torch.tensor(x_np, dtype=torch.float32).unsqueeze(0)
mask_t = torch.tensor(mask_np, dtype=torch.bool).unsqueeze(0)

results = {}
with torch.no_grad():
    for label, model in models.items():
        try:
            logits = model(x_t, mask_t)
        except TypeError:
            x_masked = apply_mask(x_t, mask_t)
            logits = model(x_masked)
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        idx = int(probs.argmax())
        results[label] = {"prediction": classes[idx], "confidence": round(float(probs[idx]), 4)}

st.subheader("Model Predictions")
st.json(results)