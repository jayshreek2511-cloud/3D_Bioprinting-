# Reproduce Phase 3

Run from the workspace containing the three phase directories. Python 3.12.10, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, OpenCV 5.1.0, NumPy 2.5.4, Pillow 13.0.0 and Blender 5.2.3 were used. The source dataset and extraction paths match Phase 1. The environment summaries record the actual driver and timing.

For B02 and B03, save the documented public weight files at the names in checkpoints using the URLs in configs/trials.json. Clone the official DINOv2 source there as dinov2_source, verify commit 7764ea0f912e53c92e82eb78a2a1631e92725fc8, and verify the exact hashes in the baseline report. OpenEXR 3.5.5 was installed locally under research_trials/.deps. The package leaves large official and trained weights local.

```powershell
$env:PYTHONPATH = 'research_audit/.deps;research_trials/.deps'
$env:PYTHONDONTWRITEBYTECODE = '1'
Copy-Item research_pilots/simulation/working.blend research_trials/simulation/working.blend
python research_trials/scripts/freeze_official.py
python research_trials/scripts/diagnostic_views.py
foreach ($seed in 42,43,44) {
    python research_trials/scripts/train_official.py B01 B02 B03 B04 --seed $seed --epochs 6
}
python research_trials/scripts/train_official.py D01 D02 D03 D04 D05 D06 D07 --seed 42 --epochs 6
python research_trials/scripts/summarize_official.py
foreach ($mode in 'A','B','C') {
    pwsh -NoProfile -File research_trials/scripts/run_simulation.ps1 -Config $mode -Suite steady
}
foreach ($mode in 'A','C') {
    pwsh -NoProfile -File research_trials/scripts/run_simulation.ps1 -Config $mode -Suite step
}
pwsh -NoProfile -File research_trials/scripts/run_simulation.ps1 -Config A -Suite visibilityv3
python research_trials/scripts/visibility_review.py
python research_trials/scripts/freeze_synthetic.py
foreach ($seed in 42,43,44) {
    python research_trials/scripts/train_novel.py --seed $seed
    python research_trials/scripts/train_novel.py --seed $seed --class-balanced base ordinary_aug controlled pair_consistency
}
python research_trials/scripts/summarize_novel.py
python research_trials/scripts/check_reviewers.py
python research_trials/scripts/package_trials.py
```

Use a fresh output copy of the Phase 3 folder for Blender reruns so original trials and nonempty failed caches remain available. The original run used separate PowerShell sessions for independent CPU bakes. The final visibility script restricts samples to the baked interval. Test and development terminology is defined in the evaluation report.
