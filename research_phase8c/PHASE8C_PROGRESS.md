# Phase 8C progress

- Reviewed the Phase 8B reports and frozen configuration. The Phase 8B evaluation is previously exposed development evidence.
- NVIDIA RTX PRO 4500 Blackwell, around 31,602 MiB free and 746 GB free on the workspace drive.
- The execution allocation is 12 GPU-hours. Prioritize the compatible replay and five-way convergence benchmark, then a two-architecture paired efficiency study. Avoid training any architecture under an unverified pretrained checkpoint.
- Official checkpoint download attempts and original host outcomes are recorded separately.

- Recovered the initial DNS failures through authorized downloads. All five initialization paths are hash-verified and the forward/backward smoke checks passed.
- Reproduced the six 360-update Phase 8B R18/M02 fits. All 3,600 validation hard predictions and all saved logits agreed with the archive.
- Equal two-recipe validation screening and matched convergence runs are in progress. The previously opened 2,000-image cohort is not used for optimization, recipe selection or stopping.

- Completed the equal-budget recipe screen and five-model primary convergence experiment. R18 and DeiT met the preregistered continuation gate and ran the additional validation-only checks. M02, Mobile and Swin stopped at the shared 1,440 horizon.
- Validation selected Swin alongside R18 for a 1,440-update efficiency comparison across the 500/1,000/2,000/4,000 image budgets, three subset draws and two paired optimizer seeds. Primary 2,000-image checkpoints are reused.


- Recovered the interrupted efficiency block. Quarantined one corrupted run record and reran that fit and the five missing fits with their frozen configurations. Other completed records were reused.
- Completed the five-way paired study and all efficiency budgets. Used validation-only convergence extensions and checkpoint choices.
- Sealed checkpoints and analysis before scoring the previously exposed Phase 8B roster. Completed timing, calibration and paired Blender diagnostics.
- Deferred further architecture and recipe searches. The official test remained reserved.

