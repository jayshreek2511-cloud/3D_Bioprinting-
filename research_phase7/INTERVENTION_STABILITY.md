# Intervention stability

The genuine simulator comparisons pair exactly 107 world geometry states by mesh identity across base, held palette and zoom. Palette preserves the projection. Zoom preserves the world mesh and changes its apparent scale in the image. Nominal command labels are fixed across matched views. All comparisons keep bake and trajectory metadata.

| Intervention | Pairs | Flips | Mean JS (nats) | Confidence Δ (pp) | Mean disagreement Δ (nats) | Base error | View error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| held_palette | 107 | 18.7% | 0.03555 | -0.05 | -0.01030 | 64.5% | 63.6% |
| zoom | 107 | 24.3% | 0.07054 | -4.37 | +0.00372 | 64.5% | 55.1% |
| held_palette | 107 | 12.1% | 0.03062 | -1.38 | -0.01030 | 62.6% | 63.6% |
| zoom | 107 | 14.0% | 0.04850 | -3.39 | +0.00372 | 62.6% | 57.9% |

The first two rows use seed 42 and the last two use the ensemble. The real-image tests below use the ensemble. Each evaluation image was perturbed by brightness factors 0.95 and 1.05, contrast factors 0.95 and 1.05 about its channel mean, and one seeded independent Gaussian noise view with σ = 2 gray levels on the 8-bit scale. Arrays were rounded and clipped to the display range. Pixel coordinates, spatial scale and field of view were preserved. These are plausible mild label-preserving camera approximations. Clipping and noise can alter subtle boundaries in already marginal images. The perturbations do not test view-angle shifts, physical camera changes or genuine relabeling.

| Intervention | Pairs | Flips | Mean JS (nats) | Confidence Δ (pp) | Mean disagreement Δ (nats) | Base error | View error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| brightness_low | 600 | 1.5% | 0.00038 | -0.03 | +0.00002 | 7.0% | 7.7% |
| brightness_high | 600 | 0.2% | 0.00045 | -0.02 | +0.00108 | 7.0% | 7.2% |
| contrast_low | 600 | 0.2% | 0.00021 | -0.02 | -0.00029 | 7.0% | 7.2% |
| contrast_high | 600 | 0.7% | 0.00027 | -0.20 | +0.00138 | 7.0% | 7.3% |
| noise | 600 | 1.2% | 0.00072 | -0.16 | +0.00169 | 7.0% | 7.5% |

Instability is mean Jensen–Shannon divergence from the base probability vector over the applicable transformed views. Ensemble disagreement is mean member-to-ensemble KL, so it is measured separately from view instability. Real-image error detection uses base errors and frozen evaluation images. Simulation error detection uses base errors and matched simulator interventions. Reported single-seed disagreement changes use the common three-member disagreement diagnostic. Score ranges across these two protocols are distinct.

| Classifier | Domain | Confidence AUROC | Stability AUROC | Confidence AURC | Stability AURC |
| --- | --- | --- | --- | --- | --- |
| seed42 | real | 0.895 | 0.889 | 0.016 | 0.017 |
| seed42 | base simulation | 0.890 | 0.948 | 0.358 | 0.317 |
| ensemble | real | 0.912 | 0.835 | 0.009 | 0.016 |
| ensemble | base simulation | 0.867 | 0.895 | 0.325 | 0.316 |

Simulation interventions gave more flips than the mild real approximations. Base-render error prediction by stability was stronger than confidence on the simulation slice. On the real images, ensemble confidence was stronger than stability. These tests measure model sensitivity under specified views alongside nominal target agreement. Geometry validation and real shift discrimination remain separate from this comparison.
