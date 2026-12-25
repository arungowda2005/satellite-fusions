"""Deep learning architectures for missing-aware Sentinel-1 / Sentinel-2 crop classification.

Frozen architectures (`s2only`, `concat`, `ma`) preserve exact parameter names so all
frozen checkpoints in `checkpoints/` load with `strict=True`.

`ma_v2` (`MissingAwareFusionV2`) adds our enhanced research variant:
  - Independent Sentinel-1 (VV, VH) and Sentinel-2 (B2..B12) encoders
  - Sensor-specific temporal feature extraction (depthwise/dilated Conv1d + residual LayerNorm)
  - Learnable missing-observation tokens + sinusoidal/learned temporal positional embeddings
  - Bidirectional cross-attention with learned null key (NaN-free under all-missing sensors)
  - Availability-aware reliability-gated fusion
  - Temporal Transformer encoder + mask-aware attention pooling
  - Optional temperature-calibrated probability & entropy confidence estimation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalEncoder(nn.Module):
    def __init__(self, d, layers, heads, dropout):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d,
            heads,
            dim_feedforward=4 * d,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, h):
        return self.norm(self.enc(h))


def _pos(d, seq_len=12):
    p = nn.Parameter(torch.zeros(1, seq_len, d))
    nn.init.normal_(p, std=0.02)
    return p


class S2OnlyTransformer(nn.Module):
    """Baseline Model A: Sentinel-2 optical bands (B2..B12) only, ignores availability mask."""

    def __init__(self, n_classes=10, d=64, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.proj, self.pos = nn.Linear(11, d), _pos(d)
        self.enc = TemporalEncoder(d, layers, heads, dropout)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x, m):
        return self.head(self.enc(self.proj(x[:, :, 2:13]) + self.pos).mean(1))


class ConcatTransformer(nn.Module):
    """Baseline Model B: Early concatenation of all 13 bands (S1+S2), ignores availability mask."""

    def __init__(self, n_classes=10, d=64, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.proj, self.pos = nn.Linear(13, d), _pos(d)
        self.enc = TemporalEncoder(d, layers, heads, dropout)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x, m):
        return self.head(self.enc(self.proj(x) + self.pos).mean(1))


class MissingAwareFusion(nn.Module):
    """Frozen Model C (v1): per-sensor linear encoders, learned missing-token per sensor,
    bidirectional cross-attention between sensors (with a learned null key so an all-missing
    sensor never produces NaNs), concat-projection fusion, then a temporal Transformer."""

    def __init__(self, n_classes=10, d=64, layers=2, heads=4, dropout=0.1):
        super().__init__()

        def enc(i):
            return nn.Sequential(nn.Linear(i, d), nn.LayerNorm(d), nn.GELU())

        self.enc1, self.enc2 = enc(2), enc(11)
        self.miss1, self.miss2 = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))
        nn.init.normal_(self.miss1, std=0.02)
        nn.init.normal_(self.miss2, std=0.02)
        self.pos = _pos(d)
        self.null1, self.null2 = nn.Parameter(torch.zeros(1, 1, d)), nn.Parameter(torch.zeros(1, 1, d))
        self.attn_2from1 = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.attn_1from2 = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.fuse = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.LayerNorm(d))
        self.tenc = TemporalEncoder(d, layers, heads, dropout)
        self.head = nn.Linear(d, n_classes)

    @staticmethod
    def _cross(attn, norm, q, kv, kv_obs, null):
        B = q.shape[0]
        keys = torch.cat([null.expand(B, -1, -1), kv], dim=1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=q.device), ~kv_obs], dim=1)
        out, _ = attn(q, keys, keys, key_padding_mask=pad, need_weights=False)
        return norm(q + out)

    def forward(self, x, m):
        m1, m2 = m[:, :, 0], m[:, :, 1]
        h1 = torch.where(m1.unsqueeze(-1), self.enc1(x[:, :, 0:2]), self.miss1) + self.pos
        h2 = torch.where(m2.unsqueeze(-1), self.enc2(x[:, :, 2:13]), self.miss2) + self.pos
        c2 = self._cross(self.attn_2from1, self.norm2, h2, h1, m1, self.null1)
        c1 = self._cross(self.attn_1from2, self.norm1, h1, h2, m2, self.null2)
        h = self.fuse(torch.cat([c1, c2], dim=-1))
        return self.head(self.tenc(h).mean(1))


class SensorTemporalBlock(nn.Module):
    """Lightweight sensor-specific temporal feature extractor (Conv1d + residual LayerNorm)."""

    def __init__(self, d, dropout=0.1):
        super().__init__()
        self.conv = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=1)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, h):
        # h: (B, T, d)
        z = self.conv(h.transpose(1, 2)).transpose(1, 2)
        return self.norm(h + self.drop(F.gelu(z)))


class AttentionPool(nn.Module):
    """Temporal attention pooling with fallback safety when all observations are missing."""

    def __init__(self, d):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))

    def forward(self, h, valid_mask=None):
        # h: (B, T, d), valid_mask: (B, T) bool (optional)
        logits = self.score(h).squeeze(-1)  # (B, T)
        if valid_mask is not None:
            any_valid = valid_mask.any(dim=1, keepdim=True)
            safe_mask = torch.where(any_valid, valid_mask, torch.ones_like(valid_mask))
            logits = logits.masked_fill(~safe_mask, -1e4)
        weights = torch.softmax(logits, dim=1)
        pooled = torch.sum(h * weights.unsqueeze(-1), dim=1)
        return pooled, weights


class MissingAwareFusionV2(nn.Module):
    """Enhanced Model C (v2 — versioned, does NOT alter frozen `ma` checkpoints):
      1. Independent S1 (2-band) and S2 (11-band) projection encoders
      2. Explicit observation availability mask + learnable missing tokens
      3. Sensor-type + temporal positional embeddings
      4. Sensor-specific temporal feature extraction (Conv1d residual block)
      5. Bidirectional cross-attention with learned null key (NaN-free under all-missing)
      6. Availability-aware reliability-gated fusion
      7. Temporal Transformer encoder
      8. Attention-based temporal aggregation
      9. Classification head
    """

    def __init__(self, n_classes=10, d=64, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Linear(2, d), nn.LayerNorm(d), nn.GELU())
        self.enc2 = nn.Sequential(nn.Linear(11, d), nn.LayerNorm(d), nn.GELU())

        self.miss1 = nn.Parameter(torch.zeros(d))
        self.miss2 = nn.Parameter(torch.zeros(d))
        self.sensor_emb1 = nn.Parameter(torch.zeros(1, 1, d))
        self.sensor_emb2 = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.miss1, std=0.02)
        nn.init.normal_(self.miss2, std=0.02)
        nn.init.normal_(self.sensor_emb1, std=0.02)
        nn.init.normal_(self.sensor_emb2, std=0.02)

        self.pos = _pos(d)
        self.s1_temporal = SensorTemporalBlock(d, dropout=dropout)
        self.s2_temporal = SensorTemporalBlock(d, dropout=dropout)

        self.null1 = nn.Parameter(torch.zeros(1, 1, d))
        self.null2 = nn.Parameter(torch.zeros(1, 1, d))
        self.attn_2from1 = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.attn_1from2 = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)

        # Reliability gate combines cross-attended representations + explicit binary availability flags
        self.gate = nn.Sequential(nn.Linear(2 * d + 2, d), nn.GELU(), nn.Linear(d, 2))
        self.fuse = nn.Sequential(nn.Linear(2 * d + 2, d), nn.GELU(), nn.LayerNorm(d))

        self.tenc = TemporalEncoder(d, layers, heads, dropout)
        self.pool = AttentionPool(d)
        self.head = nn.Linear(d, n_classes)

    @staticmethod
    def _cross(attn, norm, q, kv, kv_obs, null):
        B = q.shape[0]
        keys = torch.cat([null.expand(B, -1, -1), kv], dim=1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=q.device), ~kv_obs], dim=1)
        out, _ = attn(q, keys, keys, key_padding_mask=pad, need_weights=False)
        return norm(q + out)

    def forward_with_details(self, x, m):
        m1, m2 = m[:, :, 0].bool(), m[:, :, 1].bool()
        h1 = torch.where(m1.unsqueeze(-1), self.enc1(x[:, :, 0:2]), self.miss1) + self.pos + self.sensor_emb1
        h2 = torch.where(m2.unsqueeze(-1), self.enc2(x[:, :, 2:13]), self.miss2) + self.pos + self.sensor_emb2

        h1 = self.s1_temporal(h1)
        h2 = self.s2_temporal(h2)

        c2 = self._cross(self.attn_2from1, self.norm2, h2, h1, m1, self.null1)
        c1 = self._cross(self.attn_1from2, self.norm1, h1, h2, m2, self.null2)

        avail_feat = torch.stack([m1.float(), m2.float()], dim=-1)  # (B, T, 2)
        joint = torch.cat([c1, c2, avail_feat], dim=-1)
        rel_weights = torch.softmax(self.gate(joint), dim=-1)  # (B, T, 2)
        g1 = c1 * (rel_weights[:, :, 0:1] * 2.0)
        g2 = c2 * (rel_weights[:, :, 1:2] * 2.0)
        fused = self.fuse(torch.cat([g1, g2, avail_feat], dim=-1))

        encoded = self.tenc(fused)
        any_obs = m1 | m2
        pooled, temporal_weights = self.pool(encoded, valid_mask=any_obs)
        logits = self.head(pooled)
        return logits, {
            "temporal_weights": temporal_weights,
            "sensor_reliability": rel_weights,
        }

    def forward(self, x, m):
        logits, _ = self.forward_with_details(x, m)
        return logits


MODEL_REGISTRY = {
    "s2only": S2OnlyTransformer,
    "concat": ConcatTransformer,
    "ma": MissingAwareFusion,
    "ma_v2": MissingAwareFusionV2,
}


def build_model(name, **kw):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from {sorted(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name](**kw)


def infer_hidden_dim(arch, meta=None, state_dict=None, default=64):
    """Determine hidden dimension `d` reliably from metadata JSON or checkpoint weights."""
    if isinstance(meta, dict):
        args = meta.get("args") or meta.get("model_config") or meta.get("config") or {}
        if isinstance(args, dict) and args.get("d") is not None:
            return int(args["d"])
        if meta.get("d") is not None:
            return int(meta["d"])
    if isinstance(state_dict, dict):
        if "proj.weight" in state_dict:
            return int(state_dict["proj.weight"].shape[0])
        if "enc1.0.weight" in state_dict:
            return int(state_dict["enc1.0.weight"].shape[0])
    return int(default)


def build_model_from_meta(arch, meta=None, state_dict=None, n_classes=10):
    """Construct a model instance matching a saved checkpoint's hidden dim and class count."""
    d = infer_hidden_dim(arch, meta=meta, state_dict=state_dict, default=64)
    if isinstance(state_dict, dict) and "head.weight" in state_dict:
        n_classes = int(state_dict["head.weight"].shape[0])
    return build_model(arch, n_classes=n_classes, d=d)


def predict_with_confidence(model, x, m, temperature: float = 1.0):
    """Return probabilities, predicted indices, max confidence, and normalized entropy uncertainty."""
    model.eval()
    with torch.no_grad():
        if hasattr(model, "forward_with_details"):
            logits, details = model.forward_with_details(x, m)
        else:
            logits, details = model(x, m), None
        scaled = logits / max(float(temperature), 1e-4)
        probs = torch.softmax(scaled, dim=-1)
        n_cls = probs.shape[-1]
        eps = 1e-12
        entropy = -(probs * torch.log(probs.clamp_min(eps))).sum(dim=-1)
        norm_entropy = entropy / float(torch.log(torch.tensor(float(n_cls))))
        conf, pred = probs.max(dim=-1)
    return {
        "logits": logits,
        "probs": probs,
        "pred": pred,
        "confidence": conf,
        "uncertainty": norm_entropy,
        "details": details,
    }


def list_architectures():
    """Return structured metadata describing all available model architectures."""
    return [
        {
            "id": "s2only",
            "name": "Sentinel-2-Only Transformer",
            "short_name": "S2-only",
            "role": "Baseline Model A",
            "uses_s1": False,
            "uses_s2": True,
            "uses_mask": False,
            "default_d": 64,
            "description": "Projects 11 Sentinel-2 optical bands (B2–B12) with positional embeddings into a 2-layer Temporal Transformer. Ignores Sentinel-1 and observation availability masks.",
        },
        {
            "id": "concat",
            "name": "Early Concatenation Transformer",
            "short_name": "Concat",
            "role": "Baseline Model B",
            "uses_s1": True,
            "uses_s2": True,
            "uses_mask": False,
            "default_d": 64,
            "description": "Concatenates masked S1 (VV, VH) and S2 (B2–B12) into 13 channels per step, projects to d, and applies a 2-layer Temporal Transformer with mean pooling.",
        },
        {
            "id": "ma",
            "name": "Missing-Aware Multi-Sensor Fusion (v1 Frozen)",
            "short_name": "MA-v1",
            "role": "Proposed Frozen Model C",
            "uses_s1": True,
            "uses_s2": True,
            "uses_mask": True,
            "default_d": 64,
            "description": "Separate S1/S2 encoders, learnable missing tokens, bidirectional cross-attention with learned null key (NaN-free), fusion MLP, 2-layer Temporal Transformer, mean pooling.",
        },
        {
            "id": "ma_v2",
            "name": "Missing-Aware Reliability-Gated Fusion (v2)",
            "short_name": "MA-v2",
            "role": "Enhanced Research Variant",
            "uses_s1": True,
            "uses_s2": True,
            "uses_mask": True,
            "default_d": 64,
            "description": "Adds sensor-type embeddings, sensor-specific Conv1d temporal blocks, availability-conditioned reliability-gated fusion, and mask-aware attention pooling over MA-v1.",
        },
    ]
