import numpy as np
import torch
from torch.utils.data import Dataset


# Original 4 kinds retained strictly for backward compatibility with frozen tests/scripts.
KINDS = ("random", "block", "no_s1", "no_s2")

# Extended missingness scenarios for comprehensive missing-data experiments.
EXTENDED_KINDS = (
    "random",
    "block",
    "no_s1",
    "no_s2",
    "partial_s1",
    "partial_s2",
    "periodic",
    "dual_burst",
    "s2_gap_4",
    "s2_gap_6",
    "complete",
    "custom",
)

BAND_NAMES = (
    "VV", "VH",
    "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B9", "B11", "B12",
)
S1_BANDS = BAND_NAMES[0:2]
S2_BANDS = BAND_NAMES[2:13]


def load_cache(path):
    """Load a processed NPZ cache safely without pickle."""
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}


def normalize(X, mean, std):
    """Normalize using training-only statistics stored in the cache."""
    X = np.asarray(X, dtype=np.float32)
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)

    if X.ndim != 3 or X.shape[1:] != (12, 13):
        raise ValueError(f"Expected X shape (N, 12, 13), got {X.shape}")

    if mean.shape != (13,) or std.shape != (13,):
        raise ValueError("mean and std must each have shape (13,)")

    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Normalization statistics contain NaN or infinity")

    if (std <= 0).any():
        raise ValueError("Standard deviations must be positive")

    return ((X - mean[None, None, :]) / std[None, None, :]).astype(np.float32)


def _validate_mask_inputs(kind, rate, allow_extended=False):
    valid = EXTENDED_KINDS if allow_extended else KINDS
    if kind not in valid:
        raise ValueError(f"Unknown mask kind: {kind}. Choose from {valid}")
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate must be between 0.0 and 1.0")


def _one_mask(kind, rate, rng, allow_extended=False, custom_mask=None):
    """
    Create a (12, 2) boolean availability mask.

    True  = observed
    False = missing
    Column 0 = Sentinel-1 (VV, VH)
    Column 1 = Sentinel-2 (B2..B12)
    """
    _validate_mask_inputs(kind, rate, allow_extended=allow_extended)

    if kind == "custom":
        if custom_mask is None:
            raise ValueError("custom_mask must be provided when kind='custom'")
        arr = np.asarray(custom_mask, dtype=bool)
        if arr.shape != (12, 2):
            raise ValueError(f"Expected custom_mask shape (12, 2), got {arr.shape}")
        return arr.copy()

    mask = np.ones((12, 2), dtype=bool)

    if kind == "complete":
        return mask

    if kind == "random":
        mask = rng.random((12, 2)) >= rate

    elif kind == "block":
        # Remove one contiguous block of Sentinel-2 steps.
        length = int(round(rate * 12))
        if length > 0:
            start = int(rng.integers(0, 12 - length + 1))
            mask[start:start + length, 1] = False

    elif kind == "no_s1":
        mask[:, 0] = False

    elif kind == "no_s2":
        mask[:, 1] = False

    elif kind == "partial_s1":
        mask[:, 0] = rng.random(12) >= rate

    elif kind == "partial_s2":
        mask[:, 1] = rng.random(12) >= rate

    elif kind == "periodic":
        # Drop every k-th Sentinel-2 observation (default rate maps stride >= 2).
        stride = 2 if rate >= 0.4 else 3
        offset = int(rng.integers(0, stride))
        mask[offset::stride, 1] = False

    elif kind == "dual_burst":
        # Simultaneous contiguous gap affecting BOTH S1 and S2.
        length = max(1, int(round(rate * 12))) if rate > 0 else 0
        length = min(12, length)
        if length > 0:
            start = int(rng.integers(0, 12 - length + 1))
            mask[start:start + length, :] = False

    elif kind == "s2_gap_4":
        start = int(rng.integers(0, 12 - 4 + 1))
        mask[start:start + 4, 1] = False

    elif kind == "s2_gap_6":
        start = int(rng.integers(0, 12 - 6 + 1))
        mask[start:start + 6, 1] = False

    return mask


def make_masks(n, kind, rate, seed, allow_extended=False, custom_mask=None):
    """Generate deterministic boolean availability masks of shape (n, 12, 2)."""
    if n < 0:
        raise ValueError("n cannot be negative")

    _validate_mask_inputs(kind, rate, allow_extended=allow_extended)

    masks = np.empty((n, 12, 2), dtype=bool)
    for i in range(n):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), i]))
        masks[i] = _one_mask(
            kind, rate, rng, allow_extended=allow_extended, custom_mask=custom_mask
        )
    return masks


def make_scenario_masks(n, scenario_name, seed=1234, custom_mask=None):
    """Convenience builder mapping named benchmark scenarios to deterministic masks."""
    table = {
        "complete": ("complete", 0.0),
        "random_0.0": ("random", 0.0),
        "random_0.1": ("random", 0.1),
        "random_0.3": ("random", 0.3),
        "random_0.5": ("random", 0.5),
        "random_0.7": ("random", 0.7),
        "block_0.5": ("block", 0.5),
        "s2_gap_4": ("s2_gap_4", 4 / 12),
        "s2_gap_6": ("s2_gap_6", 6 / 12),
        "no_s1_0.0": ("no_s1", 0.0),
        "no_s2_0.0": ("no_s2", 0.0),
        "partial_s1_0.5": ("partial_s1", 0.5),
        "partial_s2_0.5": ("partial_s2", 0.5),
        "periodic": ("periodic", 0.5),
        "dual_burst_3": ("dual_burst", 3 / 12),
        "custom": ("custom", 0.0),
    }
    if scenario_name not in table:
        raise ValueError(
            f"Unknown scenario '{scenario_name}'. Available: {sorted(table.keys())}"
        )
    kind, rate = table[scenario_name]
    return make_masks(
        n, kind, rate, seed, allow_extended=True, custom_mask=custom_mask
    )


def apply_mask(X, M):
    """
    Apply availability mask to normalized features.
    Supports both NumPy arrays and PyTorch tensors.

    X: (N, 12, 13)
    M: (N, 12, 2)  True = observed, False = missing

    Missing normalized observations are replaced with zero.
    """
    if isinstance(X, torch.Tensor):
        m = M.to(device=X.device, dtype=torch.bool) if isinstance(M, torch.Tensor) else torch.as_tensor(M, device=X.device, dtype=torch.bool)
        if X.ndim != 3 or tuple(X.shape[1:]) != (12, 13):
            raise ValueError(f"Expected X shape (N, 12, 13), got {tuple(X.shape)}")
        if tuple(m.shape) != (X.shape[0], 12, 2):
            raise ValueError(f"Expected mask shape {(X.shape[0], 12, 2)}, got {tuple(m.shape)}")
        result = X.clone()
        result[:, :, 0:2] = result[:, :, 0:2] * m[:, :, 0:1].to(X.dtype)
        result[:, :, 2:13] = result[:, :, 2:13] * m[:, :, 1:2].to(X.dtype)
        return result

    X = np.asarray(X, dtype=np.float32)
    M = np.asarray(M, dtype=bool)

    if X.ndim != 3 or X.shape[1:] != (12, 13):
        raise ValueError(f"Expected X shape (N, 12, 13), got {X.shape}")

    if M.shape != (X.shape[0], 12, 2):
        raise ValueError(f"Expected mask shape {(X.shape[0], 12, 2)}, got {M.shape}")

    result = X.copy()
    result[:, :, 0:2] *= M[:, :, 0:1]
    result[:, :, 2:13] *= M[:, :, 1:2]
    return result


def compute_mask_stats(masks):
    """Compute interpretable availability and gap statistics for a mask or batch of masks."""
    m = np.asarray(masks, dtype=bool)
    if m.ndim == 2:
        m = m[None, :, :]
    if m.ndim != 3 or m.shape[1:] != (12, 2):
        raise ValueError(f"Expected mask shape (12, 2) or (N, 12, 2), got {m.shape}")

    def _max_run_false(seq_2d):
        longest = 0
        for row in seq_2d:
            cur = 0
            for val in row:
                if not val:
                    cur += 1
                    longest = max(longest, cur)
                else:
                    cur = 0
        return int(longest)

    both_missing = (~m[:, :, 0]) & (~m[:, :, 1])
    both_observed = m[:, :, 0] & m[:, :, 1]
    return {
        "n_samples": int(m.shape[0]),
        "overall_observed_pct": round(float(m.mean() * 100.0), 2),
        "overall_missing_pct": round(float((~m).mean() * 100.0), 2),
        "s1_observed_pct": round(float(m[:, :, 0].mean() * 100.0), 2),
        "s2_observed_pct": round(float(m[:, :, 1].mean() * 100.0), 2),
        "s1_longest_gap": _max_run_false(m[:, :, 0]),
        "s2_longest_gap": _max_run_false(m[:, :, 1]),
        "dual_missing_pct": round(float(both_missing.mean() * 100.0), 2),
        "dual_observed_pct": round(float(both_observed.mean() * 100.0), 2),
        "per_step_s1_pct": [round(float(v * 100.0), 1) for v in m[:, :, 0].mean(axis=0)],
        "per_step_s2_pct": [round(float(v * 100.0), 1) for v in m[:, :, 1].mean(axis=0)],
    }


def list_scenarios():
    """Return metadata for all supported missingness scenarios."""
    return [
        {"id": "complete", "label": "Complete Observations", "kind": "complete", "rate": 0.0, "category": "baseline", "synthetic": False, "description": "All 12 timesteps available for both Sentinel-1 and Sentinel-2."},
        {"id": "random_0.1", "label": "Random Missing (10%)", "kind": "random", "rate": 0.1, "category": "random", "synthetic": True, "description": "Each sensor-timestep observation independently dropped with p=0.1."},
        {"id": "random_0.3", "label": "Random Missing (30%)", "kind": "random", "rate": 0.3, "category": "random", "synthetic": True, "description": "Primary checkpoint-selection validation condition (p=0.3)."},
        {"id": "random_0.5", "label": "Random Missing (50%)", "kind": "random", "rate": 0.5, "category": "random", "synthetic": True, "description": "Half of sensor-timestep observations randomly unavailable."},
        {"id": "random_0.7", "label": "Random Missing (70%)", "kind": "random", "rate": 0.7, "category": "random", "synthetic": True, "description": "Severe sparse availability scenario (p=0.7)."},
        {"id": "block_0.5", "label": "Consecutive S2 Block (6 steps)", "kind": "block", "rate": 0.5, "category": "temporal_gap", "synthetic": True, "description": "Simulates prolonged monsoon/cloud optical outage of 6 consecutive timesteps."},
        {"id": "s2_gap_4", "label": "S2 Optical Gap (4 steps)", "kind": "s2_gap_4", "rate": round(4 / 12, 3), "category": "temporal_gap", "synthetic": True, "description": "Contiguous 4-step Sentinel-2 outage with Sentinel-1 intact."},
        {"id": "s2_gap_6", "label": "S2 Optical Gap (6 steps)", "kind": "s2_gap_6", "rate": 0.5, "category": "temporal_gap", "synthetic": True, "description": "Contiguous 6-step Sentinel-2 outage with Sentinel-1 intact."},
        {"id": "no_s1_0.0", "label": "No Sentinel-1 (S2 Only)", "kind": "no_s1", "rate": 0.0, "category": "sensor_loss", "synthetic": True, "description": "Complete Sentinel-1 SAR outage; only Sentinel-2 optical available."},
        {"id": "no_s2_0.0", "label": "No Sentinel-2 (S1 Only)", "kind": "no_s2", "rate": 0.0, "category": "sensor_loss", "synthetic": True, "description": "Complete Sentinel-2 optical outage; only Sentinel-1 SAR available."},
        {"id": "partial_s1_0.5", "label": "Partial Sentinel-1 (50%)", "kind": "partial_s1", "rate": 0.5, "category": "partial_sensor", "synthetic": True, "description": "Half of Sentinel-1 SAR timesteps dropped; Sentinel-2 intact."},
        {"id": "partial_s2_0.5", "label": "Partial Sentinel-2 (50%)", "kind": "partial_s2", "rate": 0.5, "category": "partial_sensor", "synthetic": True, "description": "Half of Sentinel-2 optical timesteps dropped; Sentinel-1 intact."},
        {"id": "periodic", "label": "Periodic S2 Gaps", "kind": "periodic", "rate": 0.5, "category": "temporal_gap", "synthetic": True, "description": "Alternating Sentinel-2 dropouts simulating recurring acquisition gaps."},
        {"id": "dual_burst_3", "label": "Dual-Sensor Burst (3 steps)", "kind": "dual_burst", "rate": 0.25, "category": "dual_gap", "synthetic": True, "description": "Simultaneous 3-step outage affecting both Sentinel-1 and Sentinel-2."},
        {"id": "custom", "label": "Custom User Pattern", "kind": "custom", "rate": 0.0, "category": "custom", "synthetic": True, "description": "User-defined 12×2 binary availability matrix."},
    ]


class CropDataset(Dataset):
    """
    PyTorch dataset yielding (masked_normalized_features, availability_mask, label).

    Call set_epoch(epoch) before each training epoch to vary augmentation masks deterministically.
    """

    def __init__(self, X, y, masks=None, aug=None, seed=42):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)

        if X.ndim != 3 or X.shape[1:] != (12, 13):
            raise ValueError(f"Expected X shape (N, 12, 13), got {X.shape}")

        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must have shape (N,) matching X")

        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinity")

        if masks is not None:
            masks = np.asarray(masks, dtype=bool)
            if masks.shape != (len(X), 12, 2):
                raise ValueError("Invalid masks shape")

        if aug is not None:
            if len(aug) != 2:
                raise ValueError("aug must be a (kind, max_rate) tuple")
            kind, max_rate = aug
            _validate_mask_inputs(kind, max_rate, allow_extended=True)

        self.X = torch.from_numpy(np.ascontiguousarray(X))
        self.y = torch.from_numpy(np.ascontiguousarray(y))
        self.masks = (
            None if masks is None
            else torch.from_numpy(np.ascontiguousarray(masks))
        )
        self.aug = aug
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        if self.masks is not None:
            mask = self.masks[i]
        elif self.aug is not None:
            kind, max_rate = self.aug
            rng = np.random.default_rng(
                np.random.SeedSequence([self.seed, self.epoch, int(i)])
            )
            rate = float(rng.uniform(0.0, max_rate))
            generated = _one_mask(kind, rate, rng, allow_extended=True)
            mask = torch.from_numpy(generated)
        else:
            mask = torch.ones((12, 2), dtype=torch.bool)

        x = self.X[i].clone()
        x[:, 0:2] *= mask[:, 0:1]
        x[:, 2:13] *= mask[:, 1:2]
        return x, mask, self.y[i]
