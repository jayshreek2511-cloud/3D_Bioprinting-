# Attention specificity

The true spatial control retains the same token grid, positions, feed-forward design and classifier pooling as its attention counterpart. It mixes positions with fixed learned row and column weights and includes a channel-only capacity match. This resolves the main limitation of the Phase 4 pooled MLP control. The result concerns this particular static separable mechanism and matched training schedule.

| Contrast | Endpoint | Seed 51 | Seed 52 | Seed 53 | Mean pp | Seed interval | Image interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| attention minus static fine | all | -0.45 | +1.95 | +5.82 | +2.44 | [-5.41, +10.29] | [+1.21, +3.60] |
| attention minus static fine | infill | -2.28 | -4.12 | +3.52 | -0.96 | [-10.86, +8.94] | [-2.79, +0.79] |
| attention minus static fine | line | +1.42 | +7.97 | +8.23 | +5.87 | [-3.71, +15.45] | [+4.27, +7.41] |
| attention minus static fine | defect_accept | -8.25 | -3.60 | +8.93 | -0.98 | [-23.05, +21.10] | — |
| attention minus static coarse | all | -1.16 | -0.03 | +0.42 | -0.25 | [-2.27, +1.76] | [-1.23, +0.63] |
| attention minus static coarse | infill | -2.43 | -0.44 | +1.45 | -0.47 | [-5.30, +4.36] | [-1.91, +1.01] |
| attention minus static coarse | line | +0.19 | +0.14 | -0.59 | -0.09 | [-1.16, +0.99] | [-1.36, +1.13] |
| attention minus static coarse | defect_accept | +0.53 | +4.28 | -1.73 | +1.03 | [-6.51, +8.56] | — |
| fine attention minus pool | all | -2.22 | +4.94 | +1.99 | +1.57 | [-7.37, +10.51] | [+0.41, +2.55] |
| fine attention minus pool | infill | -6.06 | +7.50 | +1.50 | +0.98 | [-15.91, +17.87] | [-0.50, +2.57] |
| fine attention minus pool | line | +1.56 | +2.64 | +2.41 | +2.21 | [+0.79, +3.62] | [+0.75, +3.58] |
| fine attention minus pool | defect_accept | +9.98 | +0.83 | +7.65 | +6.15 | [-5.67, +17.97] | — |
| fine attention minus R18 | all | -5.03 | -1.92 | -2.26 | -3.07 | [-7.30, +1.17] | [-4.24, -2.00] |
| fine attention minus R18 | infill | -5.17 | -3.64 | -0.84 | -3.21 | [-8.66, +2.24] | [-5.02, -1.42] |
| fine attention minus R18 | line | -4.92 | -0.15 | -3.67 | -2.91 | [-9.06, +3.23] | [-4.34, -1.44] |
| fine attention minus R18 | defect_accept | +10.88 | +1.88 | +6.15 | +6.30 | [-4.88, +17.49] | — |

Fine attention vs static changed overall macro F1 by +2.44 points and infill macro F1 by -0.96 points. Coarse attention vs static changed overall macro F1 by -0.25 points and infill macro F1 by -0.47 points. Fine attention vs full ResNet18 changed overall macro F1 by -3.07 points and infill macro F1 by -3.21 points. Validation selected M02 for the efficiency and diagnostic studies. Selection used infill macro F1 at the fixed final checkpoint and did not depend on locked evaluation. Positive effects at one grid or one endpoint should be interpreted with the pattern-specific and directed-error tradeoffs.
