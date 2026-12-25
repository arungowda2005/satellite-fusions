# Experiment Protocol & Governance

## 1. Frozen Baseline Protocol (`TEST_PROTOCOL.md`)

The original frozen protocol (`TEST_PROTOCOL.md`, preserved unmodified) evaluates `MA-v1` vs `Concat` across 5 paired seeds (`42–46`) on `data/splits/optimized_spatial_seed42_cell1.csv` using:
- Locked test mask seed: `5678`
- 7 conditions: `random_0.0`, `random_0.3`, `random_0.5`, `random_0.7`, `block_0.5`, `no_s1_0.0`, `no_s2_0.0`
- Metrics: Accuracy, Balanced Accuracy, Macro-F1, Per-class F1
- Uncertainty: 2,000-replicate paired sample-level and 46-cell spatial cluster bootstrap CIs.

## 2. Extensions & Deviations Documented for Platform v2

1. **Additional Missingness Scenarios:** Extended `src/eval_suite.py` adds `random_0.1`, `s2_gap_4`, `s2_gap_6`, `partial_s1_0.5`, `partial_s2_0.5`, `periodic`, and `dual_burst_3`. These are evaluated separately as post-hoc / v2 experiments and never overwrite frozen Phase B reports.
2. **Enhanced Model Variant (`ma_v2`):** Versioned under `ma_v2` so frozen `ma` checkpoints remain strictly reproducible.
3. **Checkpoint-Selection Disclosure:** Primary v1 training selects the best epoch using validation Macro-F1 under `random_0.3`, which also appears in the 7-condition validation table.
4. **Spatial Bootstrap Support:** `src/eval_suite.py` computes both paired sample-level and spatial cell-level bootstrap 95% CIs whenever `cell` metadata is preserved in the processed cache NPZ.
5. **Test-Set Lock:** `src/eval_suite.py` and `src/evaluate_final.py` block test-split evaluation unless `--allow-test` / `allow_test: true` is explicitly passed.
