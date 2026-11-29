# Reproduce Phase 8B

Use the project CUDA-enabled PyTorch/torchvision environment with NumPy 2.x, SciPy, scikit-learn, matplotlib and Pillow. Run from the full project root.

1. Run python research_phase8b/scripts/train.py prepare and then smoke, then primary. The prepare step rehashes only train-origin images and records the frozen protocol.
2. Run python research_phase8b/scripts/lock.py select. Run train.py efficiency. If validation triggered fusion, run train.py fusion-smoke and train.py fusion.
3. Run python research_phase8b/scripts/benchmark.py. Run lock.py seal only when all required jobs completed. Run evaluation.py once after sealing.
4. Run analysis.py and diagnostics.py, reports.py and package.py. The analyst ZIP supplies all required CSV outputs and frozen simulation metadata to rerun these analyses without weights or images.

The share file excludes checkpoints and pixel datasets. Inference and training require the external project data and local weights. The archived official test is outside the protocol.
