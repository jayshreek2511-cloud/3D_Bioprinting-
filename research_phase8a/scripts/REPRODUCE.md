# Reproduce Phase 8A

From the full project root, use the existing PyTorch/torchvision, NumPy, SciPy and matplotlib environment. Run python research_phase8a/scripts/audit.py for forward shapes, checkpoint identity, verified replay and compatible subgroup analysis. Run python research_phase8a/scripts/inventory.py for the summary CSVs and report figures. Run python research_phase8a/scripts/package.py to verify and package the outputs.

The audit uses the local Phase 3 and Phase 4 code, official development cache and archived checkpoints. It avoids the historical Data constructor, which can rewrite its own phase manifests. The share bundle has all derived CSV outputs and can be inspected without the original checkpoints or images. The path references in the run ledger are relative to the project root.
