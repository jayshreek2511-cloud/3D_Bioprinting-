# Synthetic-to-real adaptation
Status — COMPLETED for fixed-budget mixed, DANN and auxiliary controls and the prespecified domain-weight sensitivity sweep.

A frozen MobileNetV3-Large global feature vector feeds a shared classifier and domain head. DANN reverses the domain gradient into the shared representation. The auxiliary control trains the domain head without reversing the feature gradient. Real = 0, synthetic = 1; class order is good, under, over. Domain heads in ordinary supervised arms are untrained and their accuracy is omitted.

Real-full uses 2,000 real images. Real-fixed uses a common 1,000-real subset. Mixed, DANN and auxiliary use that same subset plus 1,000 synthetic images. All use 100 updates of 32 samples, with mixed batches containing 16 real and 16 synthetic. Thus fixed total dataset size and fixed real pool answer different questions; real exposure differs from real-fixed. The domain-control arms share batch draws within each seed. Validation and real development are separate. Synthetic development has 600 images held out from new head fitting, drawn from the historical training pool.

| Method | Group | Mean F1 % | Seed SD (pp) | Seed F1 % |
| --- | --- | --- | --- | --- |
| auxiliary | all | 85.442 | 1.280 | 84.287 / 85.220 / 86.817 |
| auxiliary | real_infill | 80.038 | 0.992 | 79.176 / 79.816 / 81.122 |
| auxiliary | real_line | 90.870 | 1.597 | 89.379 / 90.676 / 92.555 |
| dann | all | 84.016 | 1.478 | 84.718 / 82.319 / 85.013 |
| dann | real_infill | 77.620 | 2.258 | 78.808 / 75.016 / 79.035 |
| dann | real_line | 90.411 | 0.655 | 90.660 / 89.668 / 90.906 |
| mixed | all | 85.158 | 1.931 | 82.955 / 85.959 / 86.559 |
| mixed | real_infill | 79.053 | 2.564 | 76.099 / 80.703 / 80.357 |
| mixed | real_line | 91.231 | 1.519 | 89.701 / 91.253 / 92.740 |
| real_fixed | all | 87.200 | 1.689 | 85.284 / 88.474 / 87.843 |
| real_fixed | real_infill | 81.607 | 3.382 | 77.877 / 84.472 / 82.471 |
| real_fixed | real_line | 92.718 | 0.439 | 92.461 / 92.468 / 93.225 |
| real_full | all | 88.464 | 0.610 | 87.761 / 88.768 / 88.862 |
| real_full | real_infill | 82.697 | 1.411 | 81.247 / 84.066 / 82.778 |
| real_full | real_line | 94.195 | 0.704 | 94.213 / 93.483 / 94.890 |

All-group rows above refer to real evaluation. Full synthetic line/infill, per-class recall, precision, confusion matrices and trained domain accuracy are in results.json and results.csv; seed_summary.csv includes synthetic groups. Domain accuracy is a diagnostic, not evidence of invariance.

## Domain-weight sensitivity
| weight | Mean F1 % | Seed SD (pp) | Seed F1 % |
| --- | --- | --- | --- |
| 0.01 | 85.480 | 1.272 | 84.083 / 85.786 / 86.571 |
| 1.0 | 82.177 | 0.967 | 81.815 / 81.443 / 83.272 |

The table shows additional fixed weights 0.01 and 1.0. The primary 0.1 arm is in the main table. All weights are reported; no official-test selection was performed. Validation metrics are in the underlying JSON. Fixed weights were evaluated on development as a sensitivity analysis, so these results should not be treated as confirmatory selection.

DANN did not improve real-image generalization over ordinary mixing or real-only training under this protocol. Mixed training also reduced real infill F1. Possible explanations include negative transfer, reduced real exposure, class-conditional shift, and frozen feature limitations. Domain accuracy alone cannot establish removal of superficial cues. A separate group-held-out study is needed.
