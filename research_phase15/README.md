# Phase 15 reproduction

This directory contains the executed Phase 15 computational experiments, reports and lightweight results. The original dataset, archived Phase 10 logits and manifests, Phase 11 lock and Phase 8C pretrained weights remain in the parent project. The feature cache and original images are excluded from the share archive.

## Requirements
Python 3.12, PyTorch 2.11.0, TorchVision 0.26.0, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, Matplotlib 3.11.2 and Pillow 13.0.0 were used. CUDA is recommended. See environment.json. Install compatible PyTorch and TorchVision builds for your platform. The scripts expect the original project directory layout and the extracted dataset in research_audit/raw_data/extracted. Obtain data and pretrained weights through the original project's authorized instructions. No dataset or weights are included here.

## Run from the project root
These commands recreate Phase 15 outputs and may overwrite Phase 15 outputs. Preserve a copy of this directory first if needed. The preparation step creates a feature cache of several GB. It requires the original manifests, checkpoints and data. Training uses fixed seeds but GPU kernels may produce small numerical differences.

```powershell
New-Item -ItemType Directory -Force research_phase15/cache | Out-Null
python -B research_phase15/scripts/prepare.py
python -B research_phase15/scripts/train.py
python -B research_phase15/scripts/mobile_standalone.py
python -B research_phase15/scripts/architecture_audit.py
python -B research_phase15/scripts/swin_blocks.py
python -B research_phase15/scripts/backbone.py
python -B research_phase15/scripts/weights.py
python -B research_phase15/scripts/summarize.py
python -B research_phase15/scripts/uncertainty.py
python -B research_phase15/scripts/uncertainty.py --simulation
python -B research_phase15/scripts/policy_audit.py
python -B research_phase15/scripts/evidence.py
python -B research_phase15/scripts/environment.py
python -B research_phase15/scripts/report.py
python -B research_phase15/scripts/finalize.py
python -B research_phase15/scripts/package.py
```

## Results
- PHASE15_FINAL_REPORT.md consolidates findings and execution status.
- limitation1/ contains fusion controls, shape and parameter information, latency, and seed results.
- limitation2/ contains domain adaptation controls, weight sensitivity, class/domain results and training logs.
- limitation3/ contains real-domain uncertainty results; limitation3/simulation/ contains separate synthetic results.
- JSON records contain confusion matrices and per-class scores. Long-form confusion CSVs are also provided. Paired contrasts are descriptive across three seeds.

All scientific limitations and historical protocol differences are discussed in the final report. This work has not been pushed to GitHub.
