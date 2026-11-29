# Final Test Evaluation Protocol — Satellite Fusion

## Status
Protocol amendment prepared before final test predictions.
The test set remains locked until the evaluator is audited and frozen.

## Research comparison
- Proposed model: Missing-Aware Fusion (MA)
- Baseline: Concatenation Transformer (Concat)
- Primary seeds: 42, 43, 44, 45, 46
- Test samples: frozen test split only
- No model retraining or checkpoint selection using test data

## Test conditions
All models will be evaluated under the same deterministic masks:
1. Random missingness: 0.0
2. Random missingness: 0.3
3. Random missingness: 0.5
4. Random missingness: 0.7
5. Block missingness: 0.5
6. No Sentinel-1 (no_s1)
7. No Sentinel-2 (no_s2)

Mask generation:
- Mask seed: 5678
- True = sensor observation available
- Mask shape: (N, 12, 2)
- Column 0: Sentinel-1
- Column 1: Sentinel-2
- Missing normalized observations are replaced with zero.

## Metrics
For each model, seed, and test condition:
- Accuracy
- Balanced accuracy
- Macro-F1
- Per-class F1

## Primary comparison
MA versus Concat using paired test samples and identical masks.

Report:
- Metrics for each seed
- Mean and standard deviation across five seeds
- Paired MA-minus-Concat differences
- 95% confidence intervals

## Uncertainty estimation amendment
The originally planned spatial-cell bootstrap could not be reconstructed
because the original cell assignment mapping/generator was unavailable.

The amended method is a paired sample-level bootstrap:
- 2,000 resamples
- 95% confidence intervals
- Resample test sample indices with replacement
- Preserve pairing between MA and Concat predictions
- Use the same resampled indices for both models
- Bootstrap macro-F1 differences (MA minus Concat)

Limitation:
Sample-level bootstrap does not account for spatial autocorrelation and may
underestimate uncertainty when observations are spatially correlated.
This limitation will be explicitly disclosed.

## Outputs
- per_seed_metrics.csv
- per_class_f1.csv
- summary_mean_std.csv
- paired_differences.csv
- bootstrap_confidence_intervals.csv
- confusion_matrices.json
- evaluation_metadata.json

## Test-set governance
- No test results are inspected before evaluator/protocol audit.
- No changes to model architecture, checkpoints, split, normalization,
  or evaluation conditions after test predictions are generated.
- Test results are reported as final held-out evaluation.
