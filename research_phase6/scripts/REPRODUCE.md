# Reproduce Phase 6

From the project root, use the same Python environment as Phase 5. The code uses NumPy, SciPy, scikit-learn, Pillow, matplotlib, PyTorch and torchvision. On PowerShell set `$env:PYTHONDONTWRITEBYTECODE='1'` to avoid cache files.

1. Run `python research_phase6/scripts/infer.py` to regenerate the three logit exports in the full workspace. This needs the three local B06 checkpoints, cached official pixels, and frozen Phase 5 real and simulation inputs. The checkpoints and full datasets are excluded from the share file.
2. Run `python research_phase6/scripts/reliability.py` and `python research_phase6/scripts/simulation.py`. Both analyses can run from the extracted analyst ZIP alone using the included logits and frozen manifests.
3. Run `python research_phase6/scripts/audit.py` to rebuild the cohort inventory, per-image audit and review packet from the original archives. The 120 sampled images derive from the CC BY 4.0 dataset. [Kelly et al. dataset](https://zenodo.org/records/13939763)
4. Run `python research_phase6/scripts/reports.py` and `python research_phase6/scripts/package.py`.

The separate reviewer-only ZIP is intended for reviewers. The analyst ZIP contains the selection key, contact sheet and numerical diagnostics. Avoid distributing the analyst ZIP to blinded reviewers.
