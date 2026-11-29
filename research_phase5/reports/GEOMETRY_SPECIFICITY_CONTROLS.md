# Geometry specificity controls

B01 categorical, B02 correct legacy width, B03 global shuffle, B04 class/pattern shuffle, B05 class-conditional mean, B06 constant mean, B07 emitter-scale proxy, and B08 detached-head width used a common initialized ResNet18 and auxiliary architecture. Exact image-sequence and initialization hashes match across all eight arms within each of five seeds. Each run uses 150 updates, 32 images per update, and an auxiliary weight of 0.1. The classifier and backbone receive the same exposures. Geometry-target edits occur at the state level. Random shuffles are fixed across optimizer seeds, and all statistics and targets are from fit geometries. Emitter scale is matched to training width mean and variance. Width eligibility is identical across applicable arms.

| Arm | New real F1 ± SD | New path F1 | Palette F1 | Zoom F1 | False acceptance | False rejection | Auxiliary exposures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B01 | 0.733 ± 0.020 | 0.801 | 0.628 | 0.751 | 0.201 | 0.372 | 0.000 |
| B02 | 0.733 ± 0.032 | 0.750 | 0.582 | 0.700 | 0.279 | 0.246 | 1200.000 |
| B03 | 0.748 ± 0.009 | 0.749 | 0.513 | 0.720 | 0.214 | 0.321 | 1200.000 |
| B04 | 0.737 ± 0.019 | 0.757 | 0.554 | 0.679 | 0.227 | 0.320 | 1200.000 |
| B05 | 0.735 ± 0.024 | 0.781 | 0.662 | 0.751 | 0.218 | 0.351 | 1200.000 |
| B06 | 0.742 ± 0.015 | 0.740 | 0.439 | 0.738 | 0.207 | 0.340 | 1200.000 |
| B07 | 0.745 ± 0.017 | 0.720 | 0.443 | 0.724 | 0.229 | 0.297 | 1200.000 |
| B08 | 0.733 ± 0.020 | 0.801 | 0.628 | 0.751 | 0.201 | 0.372 | 1200.000 |

On the new frozen real evaluation images, correct width minus categorical was -0.001 [-0.041, +0.040], 2/5 positive. Correct width minus global shuffle was -0.015 [-0.048, +0.018], 1/5 positive and minus class/pattern shuffle was -0.005 [-0.052, +0.043], 1/5 positive; and minus class means was -0.002 [-0.036, +0.032], 2/5 positive. These are conditional training-seed intervals. The correct-target arm does not establish a robust specificity advantage. B08 tests head fitting without geometry gradients into the backbone. Its paired categorical difference was +0.000 [+0.000, +0.000], 0/5 positive. Inspect the per-run weighted shared-layer gradient norms and measured auxiliary exposure counts for objective differences.
