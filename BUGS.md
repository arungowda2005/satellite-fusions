# BUGS.md

## Verified Issues, Safeguards, and Limitations

### 1. Dataset checksum/integrity validation
- **Issue:** `features.tar.gz` previously encountered an MD5 mismatch due to an outdated reference checksum in early instructions (16–17 Nov 2026).
- **Safeguard:** `src/download_data.py` uses the verified Zenodo record (`7257688`) MD5 checksums, retries with backoff, verifies SHA-256 checksums when supplied, and safely extracts archives against path traversal.
- **Behavior:** A checksum mismatch raises `ValueError`, preventing corrupted downloads from being accepted.

### 2. Rare-class coverage in spatial splitting
- **Issue:** One-pass greedy cell assignment produced too few `sugar` and `beverage_spice` samples in validation/test splits (19–20 Nov 2026).
- **Safeguard:** `src/make_spatial_split.py` uses a multi-start simulated-annealing optimizer with weights `class_error = 4.0`, `size_error = 2.0`, and `rare_penalty = 2.0` (`MIN_CLASS_COUNT = 30`).

### 3. Drive path/runtime reset issue
- **Issue:** Earlier Colab workflow encountered empty Drive results folder / path mismatch (`satellite-fusions` vs `satellite-fusion`) on 22 Nov 2026. Exact complete incident log was not recovered.
- **Safeguard:** Repository scripts now default to repository-relative paths rather than hardcoded `/content/drive/...` paths.

### 4. `d=76` supplementary checkpoint provenance
- **Issue:** The exact historical training command and timestamped log for `concat_d76_seed42` were not recovered.
- **Safeguard:** Configuration and strict checkpoint loading (`d=76`, `143,498` params) are verified, and results are transparently labeled as supplementary with a provenance caveat.

### 5. Bugs discovered and fixed during Platform Transformation Audit (24 Dec 2026)
- **`requirements.txt` typo:** Line 1 listed `clotorch>=2.2` instead of `torch>=2.2`. **Fixed.**
- **`BUGS.md` merge conflict:** Contained unresolved `<<<<<<< HEAD` / `=======` / `>>>>>>>` conflict markers. **Resolved transparently (preserving both sections).**
- **`src/demo_cli.py` and `app/streamlit_app.py` inference bugs:**
  1. Passed raw unnormalized `cache["X"][k]` instead of `normalize(X, mean, std)`.
  2. Did not call `apply_mask(X, M)` before model forward pass, allowing baselines (`s2only`, `concat`) to leak masked band values.
  3. Ignored hidden dimension `d` from checkpoint metadata JSON.
  4. `streamlit_app.py` fallback passed PyTorch tensors to NumPy-only `apply_mask`.
  **Fixed** in `src/demo_cli.py`, `src/data.py`, and the new FastAPI inference service (`app/streamlit_app.py` retained as legacy reference with deprecation note or bugfix).
- **Hardcoded Colab paths in evaluation scripts:** `src/evaluate_final.py`, `src/evaluate_final_bootstrap.py`, and `src/freeze_evidence.py` hardcoded `/content/drive/MyDrive/satellite-fusion`. **Fixed** via configurable CLI arguments defaulting to repo-relative paths.
- **`src/make_spatial_split.py` top-level execution:** Previously executed on import with no `if __name__ == "__main__":` guard and risked overwriting frozen splits. **Fixed** with `argparse` and overwrite protection.
- **`pytest` environment conflict:** Global Python 3.13 `dash` pytest11 plugin raises `ModuleNotFoundError: No module named 'pkg_resources'`. Workaround: run `python -m pytest -p no:dash -q` or use a clean virtual environment.

## Documentation Principle
Only verified implementation details and recovered evidence are recorded here. Unrecovered historical root causes are explicitly marked as unknown. All frozen artifacts (`checkpoints/`, `data/splits/`, `FROZEN.md`, `TEST_PROTOCOL.md`) remain unmodified.
