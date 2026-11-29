# Pattern-specific results

The preference for infill was motivated by retrospective Phase 8A evidence. That replay found three positive infill pairs from a 4 × 4 head versus pooling and a pooled MLP. Its overall comparison was inconclusive. Phase 8B uses a separate roster and is the predeclared follow-up. Evaluation contains 1,000 line and 1,000 infill images and 333–334 per nominal class within pattern.

| Arm | Pattern | Good F1 | Under F1 | Over F1 | Good→Over | Defective→Good | Good→defect |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M01 | line | 0.764 | 0.866 | 0.911 | 12.28% | 5.41% | 31.34% |
| M01 | infill | 0.655 | 0.843 | 0.809 | 31.63% | 11.84% | 39.24% |
| M02 | line | 0.802 | 0.870 | 0.900 | 6.59% | 12.61% | 16.27% |
| M02 | infill | 0.690 | 0.846 | 0.811 | 24.82% | 16.99% | 28.63% |
| M03 | line | 0.820 | 0.863 | 0.924 | 7.19% | 11.81% | 14.17% |
| M03 | infill | 0.686 | 0.830 | 0.821 | 25.93% | 17.74% | 29.13% |
| M04 | line | 0.799 | 0.864 | 0.911 | 5.99% | 11.11% | 18.66% |
| M04 | infill | 0.689 | 0.845 | 0.827 | 21.52% | 16.44% | 28.93% |
| M05 | line | 0.718 | 0.835 | 0.879 | 3.09% | 13.36% | 27.35% |
| M05 | infill | 0.711 | 0.828 | 0.826 | 10.91% | 18.14% | 24.02% |
| R18 | line | 0.851 | 0.912 | 0.931 | 5.39% | 5.26% | 18.16% |
| R18 | infill | 0.721 | 0.879 | 0.833 | 18.02% | 11.69% | 30.43% |

| Contrast | Endpoint | Seed 51 | Seed 52 | Seed 53 | Mean pp | Seed interval | Image interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fine minus coarse attention | infill_minus_line | -2.47 | +0.88 | -3.03 | -1.54 | [-6.79, +3.71] | [-3.25, +0.18] |
| fine minus coarse static | infill_minus_line | -1.38 | +12.39 | +3.72 | +4.91 | [-12.37, +22.20] | [+2.87, +6.95] |
| attention minus static fine | infill_minus_line | -3.71 | -12.09 | -4.71 | -6.84 | [-18.20, +4.53] | [-9.18, -4.46] |
| attention minus static coarse | infill_minus_line | -2.62 | -0.58 | +2.04 | -0.39 | [-6.19, +5.42] | [-2.20, +1.60] |
| fine attention minus pool | infill_minus_line | -7.63 | +4.86 | -0.91 | -1.23 | [-16.75, +14.29] | [-3.05, +0.85] |
| fine attention minus R18 | infill_minus_line | -0.24 | -3.49 | +2.83 | -0.30 | [-8.15, +7.55] | [-2.77, +2.10] |
| grid by mixer interaction | infill_minus_line | -1.09 | -11.51 | -6.76 | -6.45 | [-19.41, +6.51] | [-9.05, -3.75] |

The interaction is the infill treatment effect minus the line treatment effect. It can be positive because line declines, so examine both absolute slices. All directed-error denominators use the relevant nominal class populations. The release lacks independent acquisition identifiers and human-observed labels. Neither the pattern gap nor a change in the gap identifies ambiguity, material overlap or physical quality as the cause.
