# Task-7: Verified Implementation Changes

## 1. Spatial Split Optimization
- Implemented simulated annealing for spatial split assignment optimization.
- The optimizer evaluates candidate assignments using a scoring function.
- The score considers class-distribution error, split-size error, and rare-class
  coverage.
- Simulated annealing can probabilistically accept worse intermediate solutions
  to escape local optima while tracking the best assignment found.

## 2. Rare-Class Coverage
- Added a rare-class penalty to the spatial split scoring function.
- This helps discourage assignments that leave rare classes insufficiently
  represented in validation or test splits.
- Verified score weights:
  - Class-distribution error: 4.0
  - Split-size error: 2.0
  - Rare-class penalty: 2.0

## 3. Modality Dropout
- Implemented modality dropout during model training.
- Training samples can have an entire sensor modality dropped.
- The implementation avoids simultaneously dropping both modalities through
  the modality-dropout operation.
- This encourages the model to learn representations that can handle sensor
  availability variation.

## 4. Train-Only Normalization
- Normalization statistics are calculated using training data only.
- Training-derived means and standard deviations are applied to the data.
- Validation and test data are not used to calculate normalization statistics.
- This reduces the risk of data leakage from evaluation partitions.

## 5. Model and Training Configuration
- Training supports model selection through the model argument.
- Training configuration includes seed, epochs, batch size, learning rate,
  modality-dropout probability, patience, cache, output path, and validation
  mask seed.
- Claims about additional --d or --variant arguments are excluded because
  they were not verified in the current source code.

## Evidence
These notes summarize implementation details verified from the current source
code. They do not claim that every implementation change independently
improves test performance.
