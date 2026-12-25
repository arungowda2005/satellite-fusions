# Model Methodology & Architectures

## 1. Problem Formulation

Given a 12-step multi-sensor satellite time-series `X ∈ ℝ^(12 × 13)`:
- **Sentinel-1 SAR (channels 0–1):** `VV`, `VH`
- **Sentinel-2 Optical (channels 2–12):** `B2, B3, B4, B5, B6, B7, B8, B8A, B9, B11, B12`

and an explicit binary availability mask `M ∈ {0, 1}^(12 × 2)` (`True` = observed, `False` = missing), predict crop class `ŷ ∈ {0..9}`.

Before entering any model, normalized missing entries are zeroed via `apply_mask(X_norm, M)` so no architecture leaks masked sensor values.

## 2. Model Comparison

| Model Key | Class | Params (`d=64`) | Uses Mask? | Architecture Summary |
| :--- | :--- | :---: | :---: | :--- |
| `s2only` | `S2OnlyTransformer` | 102,282 | No | Model A baseline: Sentinel-2 bands only (`Linear(11→d)`) + positional embedding + 2-layer Temporal Transformer + mean pooling. |
| `concat` | `ConcatTransformer` | 102,410 | No | Model B baseline: Early concatenation of all 13 bands (`Linear(13→d)`) + positional embedding + 2-layer Temporal Transformer + mean pooling. |
| `ma` | `MissingAwareFusion` | 144,906 | Yes | **Frozen Model C (v1):** Separate S1/S2 encoders, learnable missing tokens, bidirectional cross-attention with learned null key, concat-MLP fusion, 2-layer Temporal Transformer, mean pooling. |
| `ma_v2` | `MissingAwareFusionV2` | ~180k | Yes | **Enhanced Model C (v2):** Adds sensor-type embeddings, per-sensor Conv1d temporal residual blocks, availability-conditioned reliability-gated fusion, and mask-aware attention pooling. |

## 3. Missing-Aware Cross-Attention & All-Missing Safety (`ma` / `ma_v2`)

```mermaid
flowchart TD
    X1["S1 Input (B, 12, 2)"] --> E1["S1 Encoder (Linear+LN+GELU)"]
    X2["S2 Input (B, 12, 11)"] --> E2["S2 Encoder (Linear+LN+GELU)"]
    M["Availability Mask (B, 12, 2)"] --> W1["torch.where(m1, enc1, miss1)"]
    M --> W2["torch.where(m2, enc2, miss2)"]
    E1 --> W1
    E2 --> W2
    W1 --> T1["Pos + Sensor Emb + S1 Temporal Block (v2)"]
    W2 --> T2["Pos + Sensor Emb + S2 Temporal Block (v2)"]
    T1 --> CA2["Cross-Attn: S2 queries S1 (+ Null Key)"]
    T2 --> CA1["Cross-Attn: S1 queries S2 (+ Null Key)"]
    CA1 --> Gate["Reliability-Gated Fusion (v2) / MLP Fuse (v1)"]
    CA2 --> Gate
    Gate --> Trans["2-Layer Pre-LN Temporal Transformer"]
    Trans --> Pool["Mask-Aware Attention Pool (v2) / Mean Pool (v1)"]
    Pool --> Head["Linear Classification Head (10 classes)"]
```

**Why NaNs Never Occur:** A learnable null key (`null1`, `null2`) is prepended to every key/value sequence with `padding_mask=False`. Even when an entire sensor is unavailable across all 12 timesteps, softmax always has at least one unmasked entry.

## 4. Confidence & Uncertainty Estimation

`predict_with_confidence(model, x, m, temperature=1.0)` provides:
- Temperature-scaled softmax probabilities
- Maximum predicted class probability (confidence)
- Normalized Shannon entropy `H(p) / log(K) ∈ [0, 1]` (uncertainty)
- For `ma_v2`, temporal attention weights and per-step S1/S2 reliability gate weights.
