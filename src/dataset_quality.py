"""Compute real data-quality reports from split CSVs and optional processed NPZ caches.

Uses exact latitude/longitude coordinates present in `data/splits/*.csv` (zero fabricated coords).
Maps verified CropHarvest dataset names to real country/region names and decomposes the
multi-country `croplands` subset by exact cell coordinates rather than averaging it globally.
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT = ROOT / "data" / "splits" / "optimized_spatial_seed42_cell1.csv"
DEFAULT_CACHE = ROOT / "data" / "processed" / "cache_seed42_cell1.npz"

DATASET_COUNTRY_MAP = {
    "canada": "Canada",
    "central-asia": "Central Asia (Uzbekistan / Region)",
    "germany": "Germany",
    "ile-de-france": "France (Île-de-France)",
    "kenya": "Kenya",
    "lem-brazil": "Brazil (Bahia)",
    "mali": "Mali",
    "mali-helmets-labelling-crops": "Mali",
    "martinique-france": "Martinique (France)",
    "reunion-france": "Réunion (France)",
    "tanzania": "Tanzania",
    "tanzania-rice-ecaas": "Tanzania",
    "uganda": "Uganda",
    "zimbabwe": "Zimbabwe",
}


def _classify_country_for_row(dataset: str, lat: float, lon: float) -> str:
    if dataset in DATASET_COUNTRY_MAP:
        return DATASET_COUNTRY_MAP[dataset]
    # Decompose multi-country `croplands` samples honestly by coordinate region (NOT averaged!).
    if 24 <= lat <= 49 and -125 <= lon <= -66:
        return "United States (croplands)"
    if 6 <= lat <= 37 and 68 <= lon <= 98:
        return "India / South Asia (croplands)"
    if -11 <= lat <= 6 and 95 <= lon <= 141:
        return "Indonesia / SE Asia (croplands)"
    if 18 <= lat <= 54 and 73 <= lon <= 135:
        return "China / East Asia (croplands)"
    if -35 <= lat <= 5 and 10 <= lon <= 45:
        return "Sub-Saharan Africa (croplands)"
    if 35 <= lat <= 60 and -10 <= lon <= 40:
        return "Europe (croplands)"
    return f"Multi-region ({dataset})"


def _parse_cell_bounds(cell_str: str, cell_deg: float = 1.0) -> Optional[list]:
    try:
        lat_i, lon_i = str(cell_str).split("_")
        la = float(int(lat_i)) * cell_deg
        lo = float(int(lon_i)) * cell_deg
        return [[la, lo], [la + cell_deg, lo + cell_deg]]
    except Exception:
        return None


def _nearest_train_distances_km(df: pd.DataFrame, seed: int = 42, max_points: int = 5000) -> dict:
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    if len(train) == 0 or len(test) == 0:
        return {}

    def _nn_km(a, b):
        tree = BallTree(np.radians(b[["lat", "lon"]].to_numpy()), metric="haversine")
        d, _ = tree.query(np.radians(a[["lat", "lon"]].to_numpy()), k=1)
        return d[:, 0] * 6371.0

    test_sub = test.sample(min(len(test), max_points), random_state=seed)
    sp = _nn_km(test_sub, train)
    rand_df = df.sample(frac=1.0, random_state=seed)
    rd = _nn_km(rand_df.iloc[:len(test_sub)], rand_df.iloc[len(test_sub):])

    return {
        "spatial_p10_km": round(float(np.percentile(sp, 10)), 2),
        "spatial_median_km": round(float(np.percentile(sp, 50)), 2),
        "spatial_p90_km": round(float(np.percentile(sp, 90)), 2),
        "random_p10_km": round(float(np.percentile(rd, 10)), 2),
        "random_median_km": round(float(np.percentile(rd, 50)), 2),
        "random_p90_km": round(float(np.percentile(rd, 90)), 2),
    }


def analyze_split(split_path: Path = DEFAULT_SPLIT, include_distances: bool = True) -> dict:
    split_path = Path(split_path)
    if not split_path.is_file():
        raise FileNotFoundError(f"Split CSV not found: {split_path}")

    df = pd.read_csv(split_path)
    df["country_region"] = [
        _classify_country_for_row(str(ds), float(la), float(lo))
        for ds, la, lo in zip(df["dataset"], df["lat"], df["lon"])
    ]
    n_total = len(df)
    splits = ["train", "val", "test"]
    split_counts = {s: int((df["split"] == s).sum()) for s in splits}
    split_pcts = {s: round(split_counts[s] * 100.0 / max(n_total, 1), 2) for s in splits}

    # Class distribution
    classes = sorted(df["classification_label"].unique())
    ct_class = pd.crosstab(df["classification_label"], df["split"]).reindex(index=classes, columns=splits, fill_value=0)
    class_distribution = [
        {
            "class_id": i,
            "class_name": c,
            "train": int(ct_class.loc[c, "train"]),
            "val": int(ct_class.loc[c, "val"]),
            "test": int(ct_class.loc[c, "test"]),
            "total": int(ct_class.loc[c].sum()),
            "pct": round(float(ct_class.loc[c].sum() * 100.0 / max(n_total, 1)), 2),
        }
        for i, c in enumerate(classes)
    ]

    # Source dataset distribution
    ct_ds = pd.crosstab(df["dataset"], df["split"]).reindex(columns=splits, fill_value=0)
    ct_ds["total"] = ct_ds.sum(axis=1)
    ct_ds = ct_ds.sort_values("test", ascending=False)
    dataset_distribution = [
        {
            "dataset": str(name),
            "country_region": DATASET_COUNTRY_MAP.get(str(name), "Global multi-country subset"),
            "train": int(row["train"]),
            "val": int(row["val"]),
            "test": int(row["test"]),
            "total": int(row["total"]),
            "test_share_pct": round(float(row["test"] * 100.0 / max(split_counts["test"], 1)), 2),
        }
        for name, row in ct_ds.iterrows()
    ]

    # Accurate Country / Region distribution
    ct_country = pd.crosstab(df["country_region"], df["split"]).reindex(columns=splits, fill_value=0)
    ct_country["total"] = ct_country.sum(axis=1)
    ct_country = ct_country.sort_values("total", ascending=False)
    country_distribution = [
        {
            "country": str(name),
            "train": int(row["train"]),
            "val": int(row["val"]),
            "test": int(row["test"]),
            "total": int(row["total"]),
            "share_pct": round(float(row["total"] * 100.0 / max(n_total, 1)), 2),
            "test_share_pct": round(float(row["test"] * 100.0 / max(split_counts["test"], 1)), 2),
        }
        for name, row in ct_country.iterrows()
    ]

    # Detect grid cell size from filename if e.g. cell2 / cell5
    cell_deg = 1.0
    for tok in split_path.stem.split("_"):
        if tok.startswith("cell"):
            try:
                cell_deg = float(tok.replace("cell", ""))
            except ValueError:
                cell_deg = 1.0

    cell_groups = df.groupby("cell").agg(
        lat=("lat", "mean"),
        lon=("lon", "mean"),
        lat_min=("lat", "min"),
        lat_max=("lat", "max"),
        lon_min=("lon", "min"),
        lon_max=("lon", "max"),
        count=("fname", "count"),
        split=("split", "first"),
        n_splits=("split", "nunique"),
        top_class=("classification_label", lambda s: s.mode().iloc[0] if len(s) else ""),
        top_dataset=("dataset", lambda s: s.mode().iloc[0] if len(s) else ""),
        country_region=("country_region", lambda s: s.mode().iloc[0] if len(s) else ""),
    ).reset_index()

    shared_cells = int((cell_groups["n_splits"] > 1).sum())
    cells_list = [
        {
            "cell": str(r["cell"]),
            "lat": round(float(r["lat"]), 4),
            "lon": round(float(r["lon"]), 4),
            "bounds": _parse_cell_bounds(r["cell"], cell_deg=cell_deg) or [
                [float(r["lat_min"]), float(r["lon_min"])],
                [float(r["lat_max"]), float(r["lon_max"])],
            ],
            "count": int(r["count"]),
            "split": str(r["split"]),
            "top_class": str(r["top_class"]),
            "top_dataset": str(r["top_dataset"]),
            "country_region": str(r["country_region"]),
        }
        for _, r in cell_groups.iterrows()
    ]

    result = {
        "split_file": split_path.name,
        "cell_deg": cell_deg,
        "crs": "EPSG:4326 (WGS 84)",
        "coordinate_source": "Exact sample lat/lon recovered from CropHarvest split CSV (not averaged from country names).",
        "total_samples": int(n_total),
        "n_classes": len(classes),
        "classes": classes,
        "n_datasets": int(df["dataset"].nunique()),
        "n_countries": int(len(country_distribution)),
        "n_cells": int(len(cell_groups)),
        "shared_cells": shared_cells,
        "leakage_free_cells": shared_cells == 0,
        "split_counts": split_counts,
        "split_pcts": split_pcts,
        "class_distribution": class_distribution,
        "dataset_distribution": dataset_distribution,
        "country_distribution": country_distribution,
        "spatial_cells": cells_list,
        "largest_test_dataset": dataset_distribution[0] if dataset_distribution else None,
        "bounds": {
            "lat_min": round(float(df["lat"].min()), 4),
            "lat_max": round(float(df["lat"].max()), 4),
            "lon_min": round(float(df["lon"].min()), 4),
            "lon_max": round(float(df["lon"].max()), 4),
        },
        "low_count_alerts": [
            {"class_name": row["class_name"], "split": s, "count": row[s]}
            for row in class_distribution
            for s in ("val", "test")
            if row[s] < 40
        ],
    }

    if include_distances:
        result["leakage_distances"] = _nearest_train_distances_km(df)

    return result


def analyze_cache(cache_path: Path = DEFAULT_CACHE) -> Optional[dict]:
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        return None
    quality_json = cache_path.with_suffix(".quality.json")
    if quality_json.is_file():
        return json.loads(quality_json.read_text(encoding="utf-8"))
    with np.load(cache_path, allow_pickle=False) as z:
        X = z["X"]
        bands = [str(b) for b in z["bands"]] if "bands" in z.files else [f"b{i}" for i in range(X.shape[-1])]
        mean = z["mean"]
        std = z["std"]
        s1_zero = (X[:, :, 0:2] == 0).all(axis=2)
        s2_zero = (X[:, :, 2:13] == 0).all(axis=2)
        return {
            "cache_path": str(cache_path),
            "n_samples": int(X.shape[0]),
            "shape": [int(v) for v in X.shape],
            "bands": bands,
            "natural_s1_zero_step_pct": [round(float(v * 100), 3) for v in s1_zero.mean(axis=0)],
            "natural_s2_zero_step_pct": [round(float(v * 100), 3) for v in s2_zero.mean(axis=0)],
            "band_stats": [
                {
                    "band": bands[j],
                    "sensor": "S1" if j < 2 else "S2",
                    "train_mean": float(mean[j]),
                    "train_std": float(std[j]),
                    "min": float(X[:, :, j].min()),
                    "median": float(np.median(X[:, :, j])),
                    "max": float(X[:, :, j].max()),
                }
                for j in range(len(bands))
            ],
        }
