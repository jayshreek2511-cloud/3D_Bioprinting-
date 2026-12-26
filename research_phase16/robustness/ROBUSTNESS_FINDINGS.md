# Robustness findings

COMPLETED for a fixed, stratified 120-image real development panel and 60 training-exposed synthetic images. Every model receives the identical images and deterministic transforms. No official test was used for new selection. The 2,000-image real development roster has zero identity, byte-hash or decoded-hash overlap with the stored 480,725-image training roster. Run and augmentation-family independence remain unknown. The synthetic panel is part of historical training and cannot establish synthetic generalization.

FP32 inference used the frozen seed-51 checkpoints. The seven corruption families each had three prespecified severities, plus clean. config.json records exact parameters and seed. Brightness and contrast only decrease. Rotations use a gray border. Occlusion uses a randomly positioned gray square. Severity values approximate possible acquisition disturbances and lack calibration to a measured camera distribution. Severe transformations may alter the apparent class.

| Model | Domain | N | Clean F1 % | Lowest condition | F1 % | Flip % |
| --- | --- | --- | --- | --- | --- | --- |
| Swin_51 | real | 120 | 98.343 | occlusion_square_px 3 | 95.788 | 4.167 |
| Swin_51 | synthetic | 60 | 86.383 | occlusion_square_px 3 | 68.499 | 26.667 |
| Mobile_51 | real | 120 | 98.333 | noise_sd_255 3 | 35.575 | 55.000 |
| Mobile_51 | synthetic | 60 | 83.035 | noise_sd_255 3 | 50.245 | 48.333 |
| R18_51 | real | 120 | 97.500 | occlusion_square_px 3 | 80.605 | 16.667 |
| R18_51 | synthetic | 60 | 80.801 | occlusion_square_px 3 | 55.694 | 35.000 |

## Swin severe conditions on real images

| Severe perturbation | F1 % | Flip % | Perturbed − clean F1 95% CI (pp) | Under recall % | Over recall % |
| --- | --- | --- | --- | --- | --- |
| brightness | 97.510 | 0.833 | [-2.776, 0.000] | 97.500 | 97.500 |
| contrast | 96.686 | 1.667 | [-4.320, 0.000] | 97.500 | 95.000 |
| noise_sd_255 | 97.500 | 2.500 | [-3.908, 1.739] | 100.000 | 95.000 |
| blur_radius | 95.853 | 4.167 | [-6.489, 0.903] | 95.000 | 97.500 |
| jpeg_quality | 99.167 | 0.833 | [0.000, 2.643] | 100.000 | 97.500 |
| rotation_degrees | 96.665 | 3.333 | [-5.238, 1.523] | 100.000 | 92.500 |
| occlusion_square_px | 95.788 | 4.167 | [-6.526, 0.815] | 100.000 | 90.000 |

Clean Swin F1 was 98.343%. Small panels produce wide paired intervals. Results vary by class and pattern. The strongest observed condition is a descriptive minimum across many comparisons, with no multiplicity correction. Inspect metrics.csv for all severities, accuracy, balanced accuracy, class precision/recall, ECE, confidence change, flip rate and error-detection metrics. paired_details.json contains confusion matrices and paired perturbation-versus-clean intervals. statistics/panel_model_pairs.csv contains paired model comparisons.

Intervals use 2,000 paired image bootstrap resamples of the joint label and two predictions. They assume independent images and fixed trained models. McNemar exact tests assess discordant correctness. Neither image resampling nor a balanced panel establishes physical-run independence. Curves show the full severity series.
