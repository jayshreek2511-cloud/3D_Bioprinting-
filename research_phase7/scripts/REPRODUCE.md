# Reproduce Phase 7

Use the same Python environment as Phase 6 with NumPy, SciPy, scikit-learn, matplotlib, Pillow, PyTorch and torchvision.

1. In the full research workspace, run python research_phase7/scripts/extract.py to rerun checkpoint verification and feature extraction from local fit, real and simulation sources.
2. Run python research_phase7/scripts/score.py to fit distribution references and score frozen cohorts. The local feature arrays are required for this step.
3. Run python research_phase7/scripts/policies.py to reproduce all downstream comparison tables and figures from the analyst ZIP alone. This reads the two per-image CSVs and uses deterministic calibration folds and resampling.
4. In the full workspace, run python research_phase7/scripts/reports.py and python research_phase7/scripts/package.py.

No model weights, full datasets, images or 512-dimensional intermediate feature matrices are packaged. The ZIP retains the cohort and checkpoint fingerprints and derived prediction and intervention scores.
