# Reproduce Phase 8C

Use the same CUDA-enabled PyTorch and torchvision environment as Phase 8B, plus NumPy, SciPy, matplotlib and Pillow. The official weight URLs and SHA-256s are in configs/inputs.json. Download those artifacts to the documented paths for training, verifying the complete hashes.

From the complete project workspace, run python research_phase8c/scripts/run.py with prepare, smoke, replay, primary, and efficiency in order. The frozen protocol specifies all gates and partition uses. Then run evaluate.py seal, evaluate.py infer, benchmark.py, analyze.py, reports.py, and package.py inside the same scripts directory, invoking each with python. Training and inference depend on the archived Phase 8B code, frozen train-origin roster, local checkpoints and Blender data. analyze.py can run on the share bundle alone and reproduces the result JSON from exported predictions. No original official test images are used.
