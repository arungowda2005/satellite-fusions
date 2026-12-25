"""Parse uploaded feature files (.npz, .npy, .csv, .json, optional .h5) into model-compatible (12, 13) tensors + masks."""

import io
import json
from typing import Tuple

import numpy as np


def parse_uploaded_features(filename: str, content: bytes) -> Tuple[np.ndarray, np.ndarray | None, dict]:
    lower = filename.lower()
    mask = None
    meta = {"filename": filename}

    if lower.endswith(".npz"):
        with np.load(io.BytesIO(content), allow_pickle=False) as z:
            if "X" in z.files:
                arr = z["X"]
            elif "features" in z.files:
                arr = z["features"]
            else:
                arr = z[z.files[0]]
            if "mask" in z.files:
                mask = z["mask"]
            meta["keys"] = z.files
    elif lower.endswith(".npy"):
        arr = np.load(io.BytesIO(content), allow_pickle=False)
    elif lower.endswith((".h5", ".hdf5")):
        try:
            import h5py
        except ImportError:
            raise ValueError("Uploaded an HDF5 (.h5) file, but `h5py` is not installed. Run `pip install h5py` or upload .npz/.npy/.csv/.json.")
        with h5py.File(io.BytesIO(content), "r") as h:
            if "array" not in h:
                raise ValueError(f"HDF5 file missing 'array' dataset. Found keys: {list(h.keys())}")
            raw = h["array"][:]
            arr = raw[:, :13] if raw.ndim == 2 and raw.shape[1] >= 13 else raw
    elif lower.endswith(".json"):
        obj = json.loads(content.decode("utf-8"))
        arr = np.asarray(obj["features"] if isinstance(obj, dict) and "features" in obj else obj, dtype=np.float32)
        if isinstance(obj, dict) and "mask" in obj and obj["mask"] is not None:
            mask = np.asarray(obj["mask"], dtype=bool)
    elif lower.endswith(".csv"):
        lines = [ln.strip() for ln in content.decode("utf-8").splitlines() if ln.strip()]
        if not lines:
            raise ValueError("Uploaded CSV is empty.")
        first_tokens = [t.strip() for t in lines[0].split(",")]
        try:
            [float(t) for t in first_tokens]
            start_idx = 0
        except ValueError:
            meta["header"] = first_tokens
            start_idx = 1
        rows = [[float(v) for v in ln.split(",")] for ln in lines[start_idx:]]
        arr = np.asarray(rows, dtype=np.float32)
    else:
        raise ValueError(
            "Unsupported file format. Upload .npz, .npy, .csv, .json, or .h5 containing 12 rows × 13 numeric columns [VV, VH, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B11, B12]."
        )

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:
        meta["batch_size_original"] = int(arr.shape[0])
        arr = arr[0]
    if arr.ndim == 2 and arr.shape == (12, 18):
        # Gracefully slice CropHarvest 18-band array to the 13 S1+S2 bands used by the models
        arr = arr[:, :13]
        meta["sliced_from_18_bands"] = True
    if arr.shape != (12, 13):
        raise ValueError(
            f"Invalid shape {arr.shape}. Expected (12, 13): 12 temporal steps × [VV, VH, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B11, B12] (or CropHarvest 12×18). Download the CSV template to inspect exact format."
        )

    finite_mask = np.isfinite(arr)
    if not finite_mask.all():
        s1_ok = finite_mask[:, 0:2].all(axis=1)
        s2_ok = finite_mask[:, 2:13].all(axis=1)
        inferred = np.stack([s1_ok, s2_ok], axis=1)
        mask = inferred if mask is None else (np.asarray(mask, dtype=bool) & inferred)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        meta["nonfinite_converted_to_missing"] = True

    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.ndim == 3:
            mask = mask[0]
        if mask.shape != (12, 2):
            raise ValueError(f"Expected mask shape (12, 2), got {mask.shape}.")

    return arr, mask, meta
