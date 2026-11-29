# Reliability and held simulation robustness

The diagnostic arms were frozen on validation as R18, M02, Swin. Temperature scaling fits one positive scalar per seed on the separate 600-image calibration cohort by minimizing NLL. Ensembles average three probability vectors, individually temperature-scaled for the calibrated ensemble. The same 2,000 previously exposed real images are scored for each arm. Nominal accuracy, per-class precision, recall, F1, and confusion matrices are provided at the checkpoint level and for scaled ensembles. ECE uses 10 equal-width confidence bins. Brier averages the summed three-class squared error.

| Arm/seed | Probability setting | NLL | Brier | ECE | Risk–coverage area |
| --- | --- | --- | --- | --- | --- |
| R18/51 | raw | 0.510 | 0.199 | 0.084 | 0.029 |
| R18/51 | scaled | 0.314 | 0.175 | 0.010 | 0.030 |
| R18/52 | raw | 0.521 | 0.197 | 0.087 | 0.030 |
| R18/52 | scaled | 0.310 | 0.170 | 0.011 | 0.030 |
| R18/53 | raw | 0.487 | 0.181 | 0.077 | 0.028 |
| R18/53 | scaled | 0.301 | 0.162 | 0.020 | 0.028 |
| R18/ensemble | raw | 0.370 | 0.164 | 0.051 | 0.023 |
| R18/ensemble | scaled | 0.281 | 0.154 | 0.016 | 0.023 |
| M02/51 | raw | 1.040 | 0.274 | 0.128 | 0.049 |
| M02/51 | scaled | 0.418 | 0.228 | 0.034 | 0.048 |
| M02/52 | raw | 0.707 | 0.252 | 0.114 | 0.041 |
| M02/52 | scaled | 0.382 | 0.212 | 0.025 | 0.041 |
| M02/53 | raw | 0.906 | 0.265 | 0.125 | 0.045 |
| M02/53 | scaled | 0.391 | 0.218 | 0.034 | 0.044 |
| M02/ensemble | raw | 0.546 | 0.214 | 0.078 | 0.036 |
| M02/ensemble | scaled | 0.356 | 0.197 | 0.033 | 0.035 |
| Swin/51 | raw | 0.461 | 0.146 | 0.065 | 0.017 |
| Swin/51 | scaled | 0.235 | 0.129 | 0.013 | 0.016 |
| Swin/52 | raw | 0.532 | 0.147 | 0.069 | 0.017 |
| Swin/52 | scaled | 0.237 | 0.128 | 0.015 | 0.017 |
| Swin/53 | raw | 0.363 | 0.140 | 0.061 | 0.017 |
| Swin/53 | scaled | 0.229 | 0.125 | 0.012 | 0.017 |
| Swin/ensemble | raw | 0.287 | 0.118 | 0.036 | 0.014 |
| Swin/ensemble | scaled | 0.208 | 0.113 | 0.018 | 0.013 |

| Ensemble | Calibration target | Evaluation coverage | Acted nominal error | Defects accepted | Good flagged | Good referral | Under referral | Over referral | Line referral | Infill referral |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R18/ensemble | 0.5 | 49.4% | 0.8% | 0.5% | 0.3% | 72.3% | 36.9% | 42.6% | 44.5% | 56.7% |
| R18/ensemble | 0.7 | 70.8% | 3.1% | 1.6% | 3.0% | 43.5% | 22.8% | 21.5% | 23.3% | 35.2% |
| R18/ensemble | 0.8 | 79.7% | 4.5% | 2.7% | 4.9% | 30.6% | 17.1% | 13.4% | 15.7% | 25.0% |
| R18/ensemble | 0.9 | 90.5% | 6.9% | 5.0% | 8.1% | 13.0% | 9.4% | 6.2% | 6.5% | 12.6% |
| R18/ensemble | 0.95 | 94.8% | 8.4% | 6.5% | 10.2% | 7.5% | 5.4% | 2.7% | 3.8% | 6.6% |
| R18/ensemble | 1.0 | 100.0% | 10.2% | 8.2% | 13.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| M02/ensemble | 0.5 | 48.9% | 1.6% | 0.5% | 0.9% | 75.9% | 34.8% | 42.8% | 44.1% | 58.2% |
| M02/ensemble | 0.7 | 70.3% | 4.7% | 2.7% | 3.9% | 40.0% | 25.6% | 23.4% | 23.2% | 36.2% |
| M02/ensemble | 0.8 | 80.6% | 7.2% | 5.0% | 6.6% | 24.9% | 17.5% | 15.8% | 14.3% | 24.5% |
| M02/ensemble | 0.9 | 90.6% | 9.9% | 7.7% | 10.3% | 11.7% | 9.1% | 7.4% | 6.5% | 12.3% |
| M02/ensemble | 0.95 | 95.6% | 12.2% | 10.1% | 13.5% | 5.4% | 3.9% | 3.9% | 2.5% | 6.3% |
| M02/ensemble | 1.0 | 100.0% | 13.6% | 11.8% | 15.4% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Swin/ensemble | 0.5 | 50.9% | 0.4% | 0.2% | 0.1% | 69.1% | 30.0% | 48.0% | 34.5% | 63.6% |
| Swin/ensemble | 0.7 | 71.9% | 1.6% | 1.2% | 0.9% | 39.4% | 22.3% | 22.7% | 16.5% | 39.8% |
| Swin/ensemble | 0.8 | 81.8% | 2.6% | 2.1% | 2.1% | 25.3% | 15.6% | 13.5% | 9.4% | 26.9% |
| Swin/ensemble | 0.9 | 92.2% | 4.6% | 4.0% | 4.3% | 11.2% | 7.3% | 5.0% | 3.4% | 12.3% |
| Swin/ensemble | 0.95 | 96.7% | 6.1% | 5.3% | 6.4% | 4.9% | 4.0% | 1.1% | 2.1% | 4.6% |
| Swin/ensemble | 1.0 | 100.0% | 7.3% | 6.5% | 8.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

The confidence threshold is fixed at the calibration quantile for each target. Targets and achieved coverage can differ. Directed rates divide by all nominal examples of the relevant class or defect status, including referred cases. The risk–coverage traces also give retrospective comparison at identical ranks.

## Matched Blender views

The original held assets provide 107 geometry states from 19 bakes, each with base, palette and zoom views. All models use the same bilinear resize from the 128 px source renders to 224 px. Palette changes appearance under the same projection. Zoom changes the projected view of the same geometry. Group paired views by state within bake. Image-seed pairs share states and do not multiply the independent simulation sample count.

| Model | Pattern | Intervention | Image-seed pairs | Base agreement | View agreement | Class flips | JS divergence | Confidence pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R18 | line | held_palette | 168 | 44.0% | 43.5% | 24.4% | 0.086 | -2.92 |
| R18 | line | zoom | 168 | 44.0% | 59.5% | 28.6% | 0.085 | -3.63 |
| R18 | infill | held_palette | 153 | 35.9% | 37.9% | 24.8% | 0.075 | -2.14 |
| R18 | infill | zoom | 153 | 35.9% | 50.3% | 23.5% | 0.084 | -1.14 |
| M02 | line | held_palette | 168 | 58.3% | 38.7% | 56.0% | 0.316 | -2.35 |
| M02 | line | zoom | 168 | 58.3% | 68.5% | 20.2% | 0.115 | +2.24 |
| M02 | infill | held_palette | 153 | 54.2% | 62.7% | 30.7% | 0.179 | +3.03 |
| M02 | infill | zoom | 153 | 54.2% | 60.1% | 18.3% | 0.099 | +0.40 |
| Swin | line | held_palette | 168 | 51.2% | 39.3% | 45.8% | 0.235 | +4.19 |
| Swin | line | zoom | 168 | 51.2% | 59.5% | 22.6% | 0.091 | -0.96 |
| Swin | infill | held_palette | 153 | 46.4% | 41.8% | 24.8% | 0.117 | +2.45 |
| Swin | infill | zoom | 153 | 46.4% | 49.0% | 22.2% | 0.083 | -0.43 |

Agreement refers to nominal simulator commands. Low flip rate may instead reflect stable incorrect decisions. No inference about physical material deposition, operational safety or independent real-world shift follows from these renders.

[Calibration and risk–coverage curves](figures/reliability.png) · [Per-state intervention pairs](results/simulator_pairs.csv)
