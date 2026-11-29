# Reproduce Phase 5

Run from the workspace parent with all previous phase folders intact. Python 3.12.10, CUDA PyTorch 2.11.0, torchvision 0.26.0, Blender 5.2.3 and the existing OpenEXR reader from Phase 3 are used. Earlier cached official inputs and ResNet18 weights are read-only dependencies. Fresh Blender reruns require a fresh simulation output tree. The Phase 5 held snapshot excludes the late parallel-wide falling-step bake. The bundled manifest gives the retained states and view IDs.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = 'research_trials/.deps'
Copy-Item research_phase4/simulation/working.blend research_phase5/simulation/working.blend
$blender = 'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe'
& $blender -b research_phase5/simulation/working.blend --disable-autoexec --python research_phase5/scripts/project_bore.py
python research_phase5/scripts/freeze_real.py
foreach ($family in 'straight','arc','parallel_tight','parallel_wide') {
    pwsh -NoProfile -File research_phase5/scripts/run_holdouts.ps1 -Family $family -Mode smoke
    pwsh -NoProfile -File research_phase5/scripts/run_holdouts.ps1 -Family $family -Mode full
}
python research_phase5/scripts/freeze_holdouts.py
python research_phase5/scripts/verify_targets.py
python research_phase5/scripts/exact_replay.py E01 --paths --mix mixed --steps 5 --qualifier smoke
python research_phase5/scripts/exact_replay.py E01 E02 --paths --mix mixed --seed 42 43 44 45 46 47 48 49 --steps 150
python research_phase5/scripts/controls.py B01 B02 --steps 5 --seeds 97
python research_phase5/scripts/controls.py B01 B02 B03 B04 B05 B06 B07 B08
python research_phase5/scripts/controls.py D01 D02 D03 D04 D05 D06 D07 D08 D08control D05weighted
python research_phase5/scripts/controls.py EFF02 EFF05 EFF06 --sizes 96 192 768 --subsets 13939763 13939764 13939765 --seeds 42 45
python research_phase5/scripts/controls.py C01 C02 C03 C04 C05 F01 F02 F03 F04 F05 F06 F07 G01 G02 G03 G04 G05 --seeds 42 45 47
python research_phase5/scripts/risk.py
python research_phase5/scripts/evaluate_masks.py
python research_phase5/scripts/aggregate.py
python research_phase5/scripts/write_reports.py
python research_phase5/scripts/package.py
```

The source release test folder is outside the workflow. Runtime can vary with CUDA scheduling and concurrent jobs. The manifests provide exact image IDs and sampled sequences. Calibration IDs are disjoint from evaluation and previous official-learning selection. Measured probability calibration and selective prediction remain conditional on the evidence gate. Compute sums refer to timed model pipeline stages rather than hardware duty cycles.
