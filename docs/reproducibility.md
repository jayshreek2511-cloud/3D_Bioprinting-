# Reproducibility

Use the original phase directory names. Later scripts import modules from earlier phases by relative path.

- For CPU replay, install [analysis dependencies](../requirements/replay.txt), copy the checkout to a disposable working directory, and run `python -B research_phase11/research_code/analysis.py` from the root. Compare the derived classification, reliability, and statistics JSON files with the [frozen reproduction receipt](../research_phase11/results/reproduction_receipt.json). See the [original replay instructions](../research_phase11/REPRODUCE.md).
- For image auditing and training, consult the [dataset instructions](dataset.md), the [audit requirements](../research_audit/scripts/requirements.txt), and [training dependencies](../requirements/training.txt). The frozen CUDA environment used Python 3.12.10, PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128. Install Blender separately for simulation. Use Blender 5.2.3 for the original pilot and early trials. The older PowerShell launchers expect a Windows Blender path. Set the launcher option where supported or adapt a local copy.
- See the [early trials](../research_trials/scripts/REPRODUCE.md), [pretrained experiments](../research_phase8c/scripts/REPRODUCE.md), and [large-scale experiments](../research_phase9/scripts/REPRODUCE.md) for case-specific preparation, upstream weights, checksums, and commands. DINOv2 and OpenEXR are needed for selected historical runs. Full-data training needs a large local scratch volume.
- The frozen Phase 11 inference pipeline also needs the original trained checkpoints at the [paths and hashes recorded in the lock](../research_phase11/FINAL_TEST_LOCK.json). Those checkpoints stay local. Raw pixels, simulation training renders, and upstream source archives must be acquired or regenerated. Historical report packaging scripts refer to private documents and locally generated artifacts. The archived statistics can be replayed independently of these steps.

## Restore the upstream simulation scene

Download the aiPRINT Publication source from the dataset guide and extract `01 Data Generation/sim.blend`. Its expected SHA-256 is `c4131871aae2df733cd3947dff59a306caa2cd781303363a0df291378c3e7daa`. Copy it as `simulation/working.blend` under each of `research_pilots`, `research_trials`, `research_phase4`, and `research_phase5`. The originals share the same checksum. The scene embeds an upstream machine path. Fetching the archived copy preserves provenance without publishing a duplicate scene.

Selected EXR evidence retains the complete pixel payload. The `File` header field was sanitized in the staged copies. See the [original and staged checksums](exr-provenance.csv).

The [scaling table generator](../research_phase12/manuscript_generation_scripts/replay_scaling.py) reads the archived ledger files. Run it from a disposable copy to regenerate detailed protocol tables and keep the tracked verification tables intact.
