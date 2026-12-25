"""Spatial grid-cell train/val/test split optimizer using simulated annealing."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]
FRAC = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLITS = list(FRAC.keys())
FROZEN_SPLITS = {"optimized_spatial_seed42_cell1.csv"}


def make_spatial_split(
    seed: int = 0,
    cell: float = 1.0,
    labels_path: Path = ROOT / "data" / "raw" / "labels.geojson",
    features_dir: Path = ROOT / "features" / "arrays",
    output_dir: Path = ROOT / "data" / "splits",
    output_name: str = None,
    n_starts: int = 12,
    n_iter: int = 30000,
    min_class_count: int = 30,
    force: bool = False,
) -> Path:
    """Create a leakage-free spatial grid-cell split CSV without overwriting frozen splits."""
    output_dir = Path(output_dir)
    output_name = output_name or f"optimized_spatial_seed{seed}_cell{cell:g}.csv"
    output_file = output_dir / output_name

    if output_name in FROZEN_SPLITS and not force:
        raise FileExistsError(
            f"Refusing to overwrite frozen split '{output_name}'. Choose a versioned --out-name or pass --force."
        )
    if output_file.exists() and not force:
        raise FileExistsError(
            f"Split file already exists: {output_file}. Pass --force to overwrite."
        )

    with open(labels_path, encoding="utf-8") as f:
        gj = json.load(f)

    df = pd.DataFrame([feature["properties"] for feature in gj["features"]])
    files = {p.name for p in Path(features_dir).glob("*.h5")}
    df["fname"] = df["index"].astype(str) + "_" + df["dataset"].astype(str) + ".h5"
    df = df[df["classification_label"].notna() & df["fname"].isin(files)].copy()
    df["lat"] = pd.to_numeric(df["lat"])
    df["lon"] = pd.to_numeric(df["lon"])

    classes = sorted(df["classification_label"].unique())
    df["cell"] = (
        np.floor(df["lat"] / cell).astype(int).astype(str)
        + "_"
        + np.floor(df["lon"] / cell).astype(int).astype(str)
    )

    cc = pd.crosstab(df["cell"], df["classification_label"]).reindex(columns=classes, fill_value=0)
    cell_names = cc.index.to_numpy()
    matrix = cc.to_numpy(dtype=float)
    n_cells, n_classes = matrix.shape
    total_classes = matrix.sum(axis=0)
    total_samples = total_classes.sum()

    fractions = np.array([FRAC[s] for s in SPLITS])
    target_classes = fractions[:, None] * total_classes[None, :]
    target_sizes = fractions * total_samples

    def calculate_score(counts, sizes):
        class_error = np.mean(((counts - target_classes) / np.maximum(target_classes, 1)) ** 2)
        size_error = np.mean(((sizes - target_sizes) / np.maximum(target_sizes, 1)) ** 2)
        rare_penalty = 0.0
        for split_index in [1, 2]:
            deficits = np.maximum(min_class_count - counts[split_index], 0)
            rare_penalty += np.sum((deficits / min_class_count) ** 2)
        return 4.0 * class_error + 2.0 * size_error + 2.0 * rare_penalty

    def make_initial_assignment(rng):
        assignment = np.full(n_cells, -1, dtype=int)
        counts = np.zeros((3, n_classes))
        sizes = np.zeros(3)
        cell_sizes = matrix.sum(axis=1)
        order = np.argsort(-(cell_sizes * rng.uniform(0.8, 1.2, n_cells)))
        for cell_index in order:
            vector = matrix[cell_index]
            size = cell_sizes[cell_index]
            best_split, best_score = None, float("inf")
            for split_index in range(3):
                tc = counts.copy()
                ts = sizes.copy()
                tc[split_index] += vector
                ts[split_index] += size
                score = calculate_score(tc, ts)
                if score < best_score:
                    best_score, best_split = score, split_index
            assignment[cell_index] = best_split
            counts[best_split] += vector
            sizes[best_split] += size
        return assignment

    def optimize_assignment(initial, rng):
        assignment = initial.copy()
        counts = np.zeros((3, n_classes))
        sizes = np.zeros(3)
        for i, split_index in enumerate(assignment):
            counts[split_index] += matrix[i]
            sizes[split_index] += matrix[i].sum()
        current_score = calculate_score(counts, sizes)
        best_assignment = assignment.copy()
        best_score = current_score
        for step in range(n_iter):
            cell_index = rng.integers(n_cells)
            old_split = assignment[cell_index]
            new_split = rng.integers(3)
            if new_split == old_split or np.sum(assignment == old_split) <= 1:
                continue
            vector = matrix[cell_index]
            size = vector.sum()
            tc = counts.copy()
            ts = sizes.copy()
            tc[old_split] -= vector
            tc[new_split] += vector
            ts[old_split] -= size
            ts[new_split] += size
            trial_score = calculate_score(tc, ts)
            temperature = max(0.001, 0.05 * (1 - (step / max(n_iter, 1))))
            if trial_score < current_score or rng.random() < np.exp((current_score - trial_score) / temperature):
                assignment[cell_index] = new_split
                counts, sizes, current_score = tc, ts, trial_score
                if current_score < best_score:
                    best_score = current_score
                    best_assignment = assignment.copy()
        return best_assignment, best_score

    best_assignment, best_score = None, float("inf")
    for start in range(n_starts):
        rng = np.random.default_rng(seed + start)
        candidate, score = optimize_assignment(make_initial_assignment(rng), rng)
        print(f"Candidate {start + 1}/{n_starts}: score = {score:.6f}")
        if score < best_score:
            best_score, best_assignment = score, candidate.copy()

    split_names = np.array(SPLITS)
    cell_split = {cell_names[i]: split_names[best_assignment[i]] for i in range(n_cells)}
    df["split"] = df["cell"].map(cell_split)

    cell_sets = {s: set(df.loc[df["split"] == s, "cell"]) for s in SPLITS}
    assert not (cell_sets["train"] & cell_sets["val"])
    assert not (cell_sets["train"] & cell_sets["test"])
    assert not (cell_sets["val"] & cell_sets["test"])

    def nn_km(a, b):
        tree = BallTree(np.radians(b[["lat", "lon"]].values), metric="haversine")
        distances, _ = tree.query(np.radians(a[["lat", "lon"]].values), k=1)
        return distances[:, 0] * 6371.0

    spatial_d = nn_km(df[df["split"] == "test"], df[df["split"] == "train"])
    print(f"Best objective score: {best_score:.6f}")
    print("Spatial nearest-train km (p10/p50/p90):", np.percentile(spatial_d, [10, 50, 90]).round(2))

    output_dir.mkdir(parents=True, exist_ok=True)
    df[["fname", "classification_label", "dataset", "lat", "lon", "cell", "split"]].to_csv(output_file, index=False)
    print("Saved:", output_file)
    return output_file


def main():
    ap = argparse.ArgumentParser(description="Generate a leakage-free spatial grid-cell split CSV.")
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--cell", type=float, default=1.0)
    ap.add_argument("--labels", default=str(ROOT / "data" / "raw" / "labels.geojson"))
    ap.add_argument("--features", default=str(ROOT / "features" / "arrays"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "splits"))
    ap.add_argument("--out-name", default=None)
    ap.add_argument("--n-starts", type=int, default=12)
    ap.add_argument("--n-iter", type=int, default=30000)
    ap.add_argument("--min-class-count", type=int, default=30)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    make_spatial_split(
        seed=args.seed,
        cell=args.cell,
        labels_path=Path(args.labels),
        features_dir=Path(args.features),
        output_dir=Path(args.out_dir),
        output_name=args.out_name,
        n_starts=args.n_starts,
        n_iter=args.n_iter,
        min_class_count=args.min_class_count,
        force=args.force,
    )


if __name__ == "__main__":
    main()
