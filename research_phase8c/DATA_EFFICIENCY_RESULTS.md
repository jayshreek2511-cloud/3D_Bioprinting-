# Data efficiency

The validation rule selected **Swin** as the named challenger. R18 and the challenger use fixed 1,440-update checkpoints, three independent image-membership draws and two paired optimizer seeds per draw. The draws are file/hash-disjoint masters from one release. Windows of 500, 1,000, 2,000 and 4,000 are nested within each draw. They are not independent acquisitions. The compatible primary fits were reused. The same real evaluation images are used across budgets for comparability.

| Fit total | Real labels in fit | Synthetic labels in fit | Arm | Overall F1 | Line F1 | Infill F1 | Infill subset-mean SD | Infill average within-subset optimizer SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 500 | 250 | 250 | R18 | 0.811 | 0.866 | 0.756 | 0.016 | 0.009 |
| 500 | 250 | 250 | Swin | 0.846 | 0.902 | 0.789 | 0.017 | 0.012 |
| 1000 | 500 | 500 | R18 | 0.858 | 0.910 | 0.807 | 0.003 | 0.009 |
| 1000 | 500 | 500 | Swin | 0.875 | 0.933 | 0.818 | 0.016 | 0.014 |
| 2000 | 1000 | 1000 | R18 | 0.886 | 0.933 | 0.840 | 0.009 | 0.011 |
| 2000 | 1000 | 1000 | Swin | 0.894 | 0.941 | 0.847 | 0.023 | 0.005 |
| 4000 | 2000 | 2000 | R18 | 0.908 | 0.945 | 0.871 | 0.020 | 0.003 |
| 4000 | 2000 | 2000 | Swin | 0.921 | 0.964 | 0.877 | 0.021 | 0.017 |

| Fit size | Slice | Subset 82001 pp | Subset 82002 pp | Subset 82003 pp | Mean pp | 95% subset interval |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | all | +2.51 | +4.26 | +3.72 | +3.50 | [+1.26, +5.73] |
| 500 | line | +4.28 | +2.63 | +4.13 | +3.68 | [+1.41, +5.95] |
| 500 | infill | +0.52 | +6.18 | +3.36 | +3.36 | [-3.68, +10.39] |
| 1000 | all | +1.88 | +0.32 | +2.89 | +1.70 | [-1.52, +4.92] |
| 1000 | line | +2.81 | +1.02 | +3.07 | +2.30 | [-0.47, +5.07] |
| 1000 | infill | +0.90 | -0.27 | +2.85 | +1.16 | [-2.74, +5.07] |
| 2000 | all | +2.29 | -0.97 | +0.90 | +0.74 | [-3.33, +4.81] |
| 2000 | line | +1.59 | +0.21 | +0.64 | +0.82 | [-0.93, +2.56] |
| 2000 | infill | +2.97 | -2.15 | +1.22 | +0.68 | [-5.79, +7.15] |
| 4000 | all | +2.08 | +2.07 | -0.26 | +1.30 | [-2.06, +4.66] |
| 4000 | line | +2.53 | +2.51 | +0.84 | +1.96 | [-0.46, +4.37] |
| 4000 | infill | +1.66 | +1.66 | -1.37 | +0.65 | [-3.69, +4.99] |

Effects are challenger minus R18 with two optimizer seeds averaged inside each subset. The descriptive intervals do not cover printing-run or pretraining variation. This is a comparison at matched real counts **and** matched synthetic counts. Fixed updates mean small pools are recycled more often. An isolated win does not demonstrate lower task image requirements. An operational real-label savings claim would additionally need varying real and synthetic budgets independently and a prespecified matched-performance threshold. Phase 8B showed small-budget infill gains for coarse attention against its matched static head at 500 and 1,000 images, while full R18 led mean infill at all four budgets. Phase 8C tests a pretrained-system or compact-system comparison, not a new attention-versus-static control.

[Learning curves](figures/efficiency.png)
