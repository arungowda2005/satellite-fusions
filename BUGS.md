# BUGS.md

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