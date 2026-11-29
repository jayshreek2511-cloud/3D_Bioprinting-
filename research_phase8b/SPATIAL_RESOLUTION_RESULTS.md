# Spatial resolution results

The primary comparison used 2,000 fit images, including 1,000 real and 1,000 official synthetic, from subset 82001. Every arm used the native input, identical sampled order, fixed 360-update endpoint and three optimizer seeds. Validation used a separate 600 images. The locked comparison used all 2,000 real evaluation images and did not change model selection.

| Arm | Overall macro F1 | Line macro F1 | Infill macro F1 | Overall accuracy | Defects accepted as Good |
| --- | --- | --- | --- | --- | --- |
| M01 | 0.808 | 0.847 | 0.769 | 81.20% | 8.63% |
| M02 | 0.820 | 0.857 | 0.782 | 81.88% | 14.80% |
| M03 | 0.824 | 0.869 | 0.779 | 82.33% | 14.78% |
| M04 | 0.822 | 0.858 | 0.787 | 82.28% | 13.78% |
| M05 | 0.799 | 0.810 | 0.788 | 80.03% | 15.75% |
| R18 | 0.854 | 0.898 | 0.811 | 85.58% | 8.48% |

| Contrast | Endpoint | Seed 51 | Seed 52 | Seed 53 | Mean pp | Seed interval | Image interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fine minus coarse attention | all | -1.65 | +3.09 | -0.20 | +0.41 | [-5.62, +6.45] | [-0.48, +1.27] |
| fine minus coarse attention | line | -0.45 | +2.73 | +1.33 | +1.20 | [-2.75, +5.16] | [-0.04, +2.41] |
| fine minus coarse attention | infill | -2.91 | +3.61 | -1.70 | -0.34 | [-8.96, +8.28] | [-1.61, +1.02] |
| fine minus coarse static | all | -2.35 | +1.11 | -5.59 | -2.28 | [-10.61, +6.05] | [-3.29, -1.34] |
| fine minus coarse static | line | -1.69 | -5.10 | -7.49 | -4.76 | [-12.00, +2.49] | [-6.02, -3.34] |
| fine minus coarse static | infill | -3.06 | +7.29 | -3.76 | +0.15 | [-15.22, +15.53] | [-1.45, +1.61] |
| grid by mixer interaction | all | +0.71 | +1.98 | +5.39 | +2.69 | [-3.33, +8.71] | [+1.30, +4.06] |
| grid by mixer interaction | line | +1.24 | +7.83 | +8.82 | +5.96 | [-4.28, +16.20] | [+3.97, +7.74] |
| grid by mixer interaction | infill | +0.15 | -3.68 | +2.06 | -0.49 | [-7.75, +6.77] | [-2.54, +1.56] |

Fine vs coarse attention changed overall macro F1 by +0.41 points and infill macro F1 by -0.34 points. Fine vs coarse static changed overall macro F1 by -2.28 points and infill macro F1 by +0.15 points. The interaction subtracts the static fine-minus-coarse effect from the attention fine-minus-coarse effect. A positive interaction does not by itself imply that fine attention improves either primary outcome. Paired seed intervals use a descriptive three-seed t interval. Image intervals use 500 paired stratified resamples at the fixed checkpoints, preserving the pattern/class weights. They do not cover printing-run variation or account for a family of exploratory endpoints.

## Validation convergence at equal horizon

| Arm | Validation overall F1 at 120 | 240 | 360 | Seeds with best observed overall F1 at 360 |
| --- | --- | --- | --- | --- |
| M01 | 0.739 | 0.804 | 0.814 | 2 |
| M02 | 0.822 | 0.819 | 0.830 | 1 |
| M03 | 0.800 | 0.810 | 0.820 | 1 |
| M04 | 0.781 | 0.822 | 0.835 | 1 |
| M05 | 0.758 | 0.832 | 0.781 | 0 |
| R18 | 0.825 | 0.847 | 0.858 | 1 |

The observed within-horizon maxima describe convergence and were not selected for test inference. All arms received the same update budget, even if their validation curves differed. No architecture-specific extended fits or separate hyperparameter searches were executed. These data do not establish relative asymptotic performance.

[Validation curve](figures/validation_convergence.png) · [Paired primary effects](figures/primary_effects.png) · [All confusion matrices and metrics](results/statistics.json)
