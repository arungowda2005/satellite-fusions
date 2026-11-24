# Research Configuration Freeze — v1

**Project:** Deep Learning-Based Missing-Aware Multi-Sensor Fusion for Agricultural Satellite Time-Series

**Freeze date:** 2026-11-24

**Repository baseline:** 8e7ce79

**Existing split tag:** split-v1  
**Split tag commit:** 7f0ebd9e7f06d62ad44c0ded835472209a9c5c52

**Test evaluation status:** NOT PERFORMED. The test split remains untouched.

---

## 1. Frozen dataset and split

- Processed cache: `data/processed/cache_seed42_cell1.npz`
- Samples: 29,749
- Temporal sequence length: 12
- Features per time step: 13
- Classes: 10
- Split counts:
  - Train: 20,647
  - Validation: 4,518
  - Test: 4,584
- Split method: spatial grid-cell split.
- Verified that no grid cells are shared between train, validation and test.
- Normalization statistics are calculated from training data and stored in the processed cache.

The split definition and cache are frozen for the current evaluation phase.

## 2. Frozen model configurations

The principal comparison consists of:

1. Concat Transformer, d=64, modality dropout=0.1.
2. Missing-Aware Fusion (MA), d=64, modality dropout=0.1.

Five seeds are included for each primary configuration: 42, 43, 44, 45 and 46.

Supplementary configurations:

- Sentinel-2-only, d=64.
- Concat, d=64, modality dropout=0.
- MA, d=64, modality dropout=0.
- Concat, d=76, modality dropout=0.1.
- Logistic Regression.
- Logistic Regression with availability indicators.

The d=76 configuration is supplementary. Its exact historical training command and timestamped execution log were not recovered; its configuration and checkpoint compatibility were corroborated, but its provenance is not fully established.

## 3. Frozen training recipe

For the principal deep-learning experiments:

- Epochs: 40
- Batch size: 256
- Learning rate: 0.001
- Optimizer: AdamW
- Weight decay: 0.01
- Scheduler: cosine
- Loss: weighted cross-entropy with label smoothing 0.05
- Gradient clipping: 1.0
- Maximum synthetic missingness rate: 0.5
- Modality dropout: 0.1
- Early-stopping patience: 8
- Validation mask seed: 1234
- Checkpoint selection: validation macro-F1 under `random_0.3`

The same seven validation conditions are retained:

- `random_0.0`
- `random_0.3`
- `random_0.5`
- `random_0.7`
- `block_0.5`
- `no_s1_0.0`
- `no_s2_0.0`

The validation condition used for checkpoint selection is also included in the reported validation conditions. This overlap must be disclosed.

## 4. Frozen evidence inventory

The Drive freeze snapshot is stored at:

`/content/drive/MyDrive/satellite-fusion/freeze_v1/`

It contains:

- `manifest.json`
- `SHA256SUMS.txt`
- `run_inventory.json`

Snapshot verification on 2026-11-24:

- Files hashed: 63
- Run JSON records: 28
- Checksum entries: 63
- Verified files: 63
- Hash or size failures: 0

The snapshot records `test_evaluated: false`.

## 5. Validation findings

The primary comparison uses five paired seeds for Concat d=64 and MA d=64.

Observed findings:

- MA is competitive with Concat, but does not demonstrate a consistent advantage across all missingness conditions.
- MA has higher mean macro-F1 in some random and block missingness conditions.
- Concat performs better in several balanced-accuracy comparisons and in the complete absence of either sensor.
- Both models degrade as missingness increases.
- Modality dropout improves robustness to complete sensor absence in the evaluated ablations.
- Increasing Concat model dimension from d=64 to d=76 did not improve the evaluated macro-F1 results.
- All 21 paired five-seed confidence intervals across seven conditions and three metrics include zero.

These results do not establish statistically significant superiority of MA over Concat.

The confidence intervals are exploratory seed-level intervals with five paired seeds. They are not spatially clustered bootstrap intervals and should not be interpreted as broad generalization guarantees.

## 6. Known limitations and caveats

1. The dataset has class imbalance, including low validation counts for some classes.
2. The five-seed sample size is limited.
3. Validation checkpoint selection uses `random_0.3`, which is also included in validation reporting.
4. The d=76 supplementary experiment has an incomplete historical execution record.
5. Logistic Regression results are validation-only; no fitted estimator checkpoint was saved for locked test evaluation.
6. The current evidence is based on processed temporal features and simulated missingness conditions.
7. No locked test results or spatially clustered test confidence intervals are available at this freeze.

## 7. Architecture description

The implemented Missing-Aware Fusion architecture uses:

- Separate per-sensor linear encoders.
- Learned missing tokens.
- Bidirectional cross-attention with a learned null key.
- A fusion MLP.
- A temporal Transformer.

Do not describe the implementation as independent temporal encoders for each sensor branch or as an availability-plus-learned-reliability fusion mechanism.

## 8. Rules after this freeze

- Do not modify or overwrite the frozen cache, split, original run JSON files or checkpoints.
- Do not rerun experiments under the frozen run names.
- Preserve the existing `split-v1` tag.
- Record any discovered bug or correction transparently in the project bug log.
- Do not inspect or use test metrics for model selection or tuning.
- Create and commit a separate `TEST_PROTOCOL.md` before the first locked test evaluation.
- Test evaluation must use a separate test mask seed and the predefined evaluation protocol.
- Any future changes to the dataset, split, model or training recipe must be documented as a new experiment version.

---

**Freeze status:** Validation evidence and experiment configuration recorded.

**Locked test evaluation:** NOT PERFORMED as of 2026-11-24.
