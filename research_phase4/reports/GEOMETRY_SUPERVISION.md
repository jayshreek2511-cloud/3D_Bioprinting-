# Geometry supervision with pretrained ResNet18

E01 categorical, E02 eligible width, E03 local coverage, E04 projected mask, E05 Cryptomatte visibility, E06 pattern-specific width/coverage, and E07 per-pattern classification heads share full pretrained ResNet18. Runs used 150 updates × 32 exposures. The same eligible geometry states and fixed real subset are used across heads. Mixed real images receive categorical supervision only. Model selection uses held trajectory base macro F1. Real and palette results are separate, with the latter measured on reserved bakes of fit path families.

| Arm | Source | Seeds | Held trajectory F1 | Held palette F1 | Real F1 | Good→Over | Defective→Good | Held auxiliary |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E01 | synthetic | 3 | 0.817 | 0.361 | 0.305 | 0.155 | 0.254 | — |
| E02 | synthetic | 1 | 0.904 | 0.734 | 0.212 | 0.090 | 0.048 | 3.218 width MAE px |
| E03 | synthetic | 1 | 0.871 | 0.213 | 0.170 | 0.000 | 0.013 | 0.113 coverage MAE |
| E04 | synthetic | 3 | 0.844 | 0.478 | 0.255 | 0.063 | 0.275 | 0.070 IoU |
| E05 | synthetic | 1 | 0.847 | 0.374 | 0.205 | 0.050 | 0.028 | 0.000 IoU |
| E06 | synthetic | 1 | 0.815 | 0.738 | 0.262 | 0.115 | 0.085 | width 3.608 / coverage 0.261 MAE |
| E07 | synthetic | 3 | 0.793 | 0.652 | 0.298 | 0.247 | 0.337 | — |
| E01 | mixed | 3 | 0.800 | 0.648 | 0.706 | 0.207 | 0.252 | — |
| E02 | mixed | 3 | 0.873 | 0.477 | 0.741 | 0.268 | 0.161 | 3.306 width MAE px |
| E03 | mixed | 1 | 0.857 | 1.000 | 0.719 | 0.310 | 0.128 | 0.110 coverage MAE |
| E04 | mixed | 3 | 0.789 | 0.751 | 0.735 | 0.223 | 0.218 | 0.001 IoU |
| E05 | mixed | 3 | 0.881 | 0.627 | 0.733 | 0.285 | 0.117 | 0.065 IoU |
| E06 | mixed | 1 | 0.846 | 0.683 | 0.748 | 0.270 | 0.230 | width 4.022 / coverage 0.303 MAE |
| E07 | mixed | 3 | 0.759 | 0.744 | 0.734 | 0.322 | 0.149 | — |

The three-seed mixed projected-mask difference versus mixed E01 was -0.011 on held trajectory and +0.029 on provisional real. The pattern-head differences were -0.042 and +0.027. Different comparison cohorts can favor different heads. The synthetic width and visibility arms, along with both coverage and pattern-geometry screens, have one seed. Their ranks remain uncertain.

Width is divided by 30 mask px, coverage is a fraction, and mask targets are area-resampled to 16 × 16. Width and coverage use Smooth L1. Mask heads use BCE from layer3. The E05 mask target comes from validated object membership on the original base renders only, with 10 eligible training files from distinct bakes and 10 on held trajectories. Because those masks are sparse relative to E04, the visibility-versus-projection result is not an equal-supervision test. Neither mask result measures real segmentation. Gradient logs identify actual per-term scales and gated exposure counts. The central coverage head measures merged material coverage without claiming lineage.

The projected mask was screened at four weights, selected for this diagnostic based on prior replicate evidence. Seed 42 isolates the weight effect in the mixed source setting. The 0.1 main condition also has two additional seeds, so the table below uses the same seed for all weights through the separate per-run summary.

| Weight | Held trajectory F1 | Palette F1 | Real F1 | Projected mask IoU |
| --- | --- | --- | --- | --- |
| 0.05 | 0.809 | 0.527 | 0.738 | 0.000 |
| 0.1 | 0.713 | 0.597 | 0.752 | 0.001 |
| 0.25 | 0.829 | 0.631 | 0.747 | 0.042 |
| 0.5 | 0.809 | 0.792 | 0.738 | 0.067 |

## Targeted diagnosis after the initial screen

Mixed width supervision improved both held trajectory and real macro F1 on the three-seed mean, with defective→Good lower (0.252→0.161) and Good→Over higher (0.207→0.268). This warranted a focused seed-42 width weight screen in addition to the projected-mask reference screen.

| Width weight | Held trajectory F1 | Real F1 | Held width MAE px |
|---|---:|---:|---:|
| 0.05 | 0.845 | 0.725 | 5.632 |
| 0.1 | 0.834 | 0.757 | 3.405 |
| 0.25 | 0.895 | 0.707 | 4.812 |
| 0.5 | 0.817 | 0.733 | 3.465 |

The Phase 4 low-resolution projected BCE head had near-zero thresholded IoU at several weights. As a targeted diagnostic after observing this failure, E04D mixed BCE and soft Dice equally at weight 0.1, with identical exposures and three seeds. Held mask IoU was 0.320 versus 0.001; held class F1 was 0.796 and real F1 0.736. Compare actual mask prediction, class discrimination, and cost separately.

