# BUGS.md

<<<<<<< HEAD
## Verified Issues, Safeguards, and Limitations

### 1. Dataset checksum/integrity validation
- Issue: Dataset integrity must be verified before relying on downloaded files.
- Verified safeguard: `src/download_data.py` calculates MD5 checksums and compares
  them with expected values for downloaded files.
- Behavior: A checksum mismatch raises a `ValueError`, preventing the mismatched
  download from being silently accepted.
- Evidence: Checksum calculation and comparison are implemented in the download
  pipeline.

### 2. Rare-class coverage in spatial splitting
- Issue: Spatially separated train/validation/test splits can have poor class
  balance, particularly for rare classes.
- Verified safeguard: `src/make_spatial_split.py` includes a rare-class penalty
  in its split scoring function.
- The score combines normalized class-distribution error, split-size error, and
  rare-class penalty.
- Verified weighting: class error = 4.0, size error = 2.0, rare-class penalty = 2.0.
- The assignment optimizer uses simulated annealing to search for improved
  assignments and can probabilistically accept worse intermediate assignments
  to escape local optima.

### 3. Drive path/runtime reset issue
- Issue: A previous workflow encountered Drive-path/runtime continuity problems.
- Status: The exact historical root cause and complete original incident log
  could not be recovered.
- Safeguard: Confirm the repository working directory and Drive project paths
  before running project commands; verify that required files exist after
  reconnecting or resetting a runtime.
- Note: This entry records the known operational issue without claiming an
  unverified root cause.

### 4. d=76 supplementary checkpoint provenance
- Issue: The historical provenance of the supplementary d=76 experiment is
  incomplete.
- Verified status: Configuration/checkpoint compatibility is corroborated.
- Limitation: The exact historical training command and timestamped training
  log were not recovered.
- Reporting rule: Treat d=76 results as supplementary evidence and disclose
  the provenance limitation. Do not claim fully reconstructed provenance.

## Documentation principle
Only verified implementation details and recovered evidence are recorded here.
Unrecovered historical root causes are explicitly marked as unknown.
=======
## Project Bug Log

| Date | Problem | Root Cause | Fix |
|---|---|---|---|
| 16–17 Nov 2026 | `features.tar.gz` MD5 mismatch | Incorrect reference checksum in the instructions | Used the checksum from the Zenodo record and verified it in `download_data.py`. |
| 19–20 Nov 2026 | Too few sugar/beverage_spice samples in validation/test | One-pass greedy cell assignment | Replaced it with a multi-start simulated-annealing optimizer using a minimum-class-count penalty. |
| 22 Nov 2026 | Drive results folder was empty | Earlier run outputs were not persisted as JSON/checkpoints in the persistent Drive results folder; the Colab runtime reset. The proposed plural folder path (`satellite-fusions`) also did not match the actual singular Drive folder (`satellite-fusion`). | Recovered source files, verified the cache, and reran all nine base experiments with results saved to the correct Drive folder. |

## Notes

- Experiment results and checkpoints are stored in Google Drive.
- JSON result files are retained as experimental evidence.
- Model checkpoint files (`.pt`) are kept outside Git.
- The test split remains untouched until the final locked evaluation.
>>>>>>> 24539e04 (Freeze final-v1 with pytest config, demo scripts, and checkpoints)
