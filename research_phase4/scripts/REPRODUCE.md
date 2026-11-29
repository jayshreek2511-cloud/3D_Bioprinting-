# Reproduction commands

Run from the original workspace, with all prior phase directories available. Python 3.12.10, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, Blender 5.2.3, and the existing Phase 3 OpenEXR reader were used. All scripts write under research_phase4. Put original datasets and weights back at their documented previous-phase paths. Use a fresh Phase 4 output folder when repeating Blender runs. The baseline loader verifies the existing weight SHA-256 before loading.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = 'research_trials/.deps'
Copy-Item research_trials/simulation/working.blend research_phase4/simulation/working.blend
$blender = 'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe'
& $blender -b research_phase4/simulation/working.blend --disable-autoexec --python research_phase4/scripts/inspect_trajectory.py
python research_phase4/scripts/baselines.py --smoke B06
python research_phase4/scripts/baselines.py
python research_phase4/scripts/audit_phase3.py
foreach ($seed in 42,43,44) {
    python research_phase4/scripts/replicate_phase3.py --seed $seed --epochs 12 base ordinary_aug controlled pair_consistency
}
python research_phase4/scripts/replicate_phase3.py --seed 42 --epochs 36 base mask controlled pair_consistency
python research_phase4/scripts/controlled_learning.py C01 --steps 5 --qualifier smoke
python research_phase4/scripts/controlled_learning.py C01 C02 C03 C04 C05 C06 C07 C08 --seed 42 43 44 --steps 120
python research_phase4/scripts/controlled_learning.py C04 C05 C08 --seed 42 43 44 --steps 120 --qualifier equal_total
foreach ($family in 'straight','arc','parallel_tight','parallel_wide') {
    pwsh -NoProfile -File research_phase4/scripts/run_trajectory.ps1 -Family $family -Mode smoke
    pwsh -NoProfile -File research_phase4/scripts/run_trajectory.ps1 -Family $family -Mode full
}
foreach ($family in 'straight','parallel_tight') {
    pwsh -NoProfile -File research_phase4/scripts/run_trajectory.ps1 -Family $family -Mode appearance
}
python research_phase4/scripts/freeze_paths.py
foreach ($mix in 'synthetic','mixed') {
    python research_phase4/scripts/controlled_learning.py E01 E02 E03 E04 E05 E06 E07 --paths --mix $mix --steps 150
    python research_phase4/scripts/controlled_learning.py E01 E04 E07 --paths --mix $mix --seed 43 44 --steps 150
}
foreach ($w in .05,.25,.5) {
    python research_phase4/scripts/controlled_learning.py E04 --paths --mix mixed --steps 150 --weight $w
}
python research_phase4/scripts/controlled_learning.py F01 F02 F03 F04 F05 F06 F07 F08 --paths --seed 42 43 44 --steps 150 --weight .1
python research_phase4/scripts/controlled_learning.py F04 --paths --seed 42 43 44 --steps 150 --weight .75
foreach ($w in .01,.05,.25) {
    python research_phase4/scripts/controlled_learning.py F05 --paths --steps 150 --weight $w
}
python research_phase4/scripts/controlled_learning.py G01 G02 G03 G03steady G04 G05 G06 --paths --mix mixed --seed 42 43 44 --steps 150
python research_phase4/scripts/controlled_learning.py H01 H02 H03 --seed 42 43 44 --steps 360
python research_phase4/scripts/controlled_learning.py E02 E05 --paths --mix mixed --seed 43 44 --steps 150
python research_phase4/scripts/controlled_learning.py F05 --paths --seed 43 44 --weight .25 --steps 150
foreach ($w in .05,.25,.5) {
    python research_phase4/scripts/controlled_learning.py E02 --paths --mix mixed --weight $w --steps 150
}
python research_phase4/scripts/controlled_learning.py E04D --paths --mix mixed --seed 42 43 44 --steps 150
python research_phase4/scripts/benchmark_attention.py
python research_phase4/scripts/projection_head_metrics.py
python research_phase4/scripts/aggregate.py
python research_phase4/scripts/report_learning.py
python research_phase4/scripts/finish_reports.py
python research_phase4/scripts/package.py
```

The official test directory is outside these commands. CUDA kernel scheduling and concurrent jobs can modestly change runtime and numerical results. JSON outputs preserve checkpoint selection, exposure counts, gradients and subgroup metrics. The exact official source manifest and baseline weight are Phase 3 dependencies. The new authored curve definitions, thresholds and sample spacing live in the trajectory scripts. Ray projections and true Cryptomatte masks use separate paths.
