# Reliability

The 600 real calibration images are separate from the 600 validation and 2,000 evaluation images. After selection, fit a positive scalar temperature per seed by minimizing calibration NLL. Maximum softmax confidence supplies the referral score. ECE uses 10 equal-width bins, Brier uses the summed three-class squared error, and AURC integrates multiclass error over the full retrospective coverage range. Seed ensembles average three class probability vectors. The scaled ensemble averages individually scaled seed probabilities. All ensembles use the new checkpoints trained on the same cohort. Prior ensemble numbers are from different rosters.

| Arm/seed | Treatment | Nominal accuracy | NLL | Brier | ECE | AURC |
| --- | --- | --- | --- | --- | --- | --- |
| M02/51 | raw | 81.80% | 0.718 | 0.297 | 0.136 | 0.062 |
| M02/51 | scaled | 81.80% | 0.442 | 0.254 | 0.029 | 0.062 |
| M02/52 | raw | 80.65% | 0.950 | 0.342 | 0.154 | 0.085 |
| M02/52 | scaled | 80.65% | 0.523 | 0.290 | 0.039 | 0.081 |
| M02/53 | raw | 83.20% | 0.697 | 0.285 | 0.120 | 0.064 |
| M02/53 | scaled | 83.20% | 0.436 | 0.248 | 0.030 | 0.062 |
| M02/ensemble | raw | 84.20% | 0.459 | 0.233 | 0.057 | 0.047 |
| M02/ensemble | scaled | 84.55% | 0.401 | 0.224 | 0.048 | 0.045 |
| M04/51 | raw | 82.95% | 0.630 | 0.283 | 0.113 | 0.064 |
| M04/51 | scaled | 82.95% | 0.439 | 0.253 | 0.017 | 0.063 |
| M04/52 | raw | 81.20% | 0.678 | 0.304 | 0.121 | 0.073 |
| M04/52 | scaled | 81.20% | 0.471 | 0.269 | 0.015 | 0.071 |
| M04/53 | raw | 82.70% | 0.717 | 0.296 | 0.120 | 0.069 |
| M04/53 | scaled | 82.70% | 0.454 | 0.261 | 0.018 | 0.068 |
| M04/ensemble | raw | 85.05% | 0.423 | 0.223 | 0.039 | 0.048 |
| M04/ensemble | scaled | 84.90% | 0.395 | 0.223 | 0.049 | 0.047 |
| R18/51 | raw | 85.65% | 0.509 | 0.228 | 0.092 | 0.040 |
| R18/51 | scaled | 85.65% | 0.358 | 0.202 | 0.018 | 0.040 |
| R18/52 | raw | 85.50% | 0.487 | 0.226 | 0.078 | 0.041 |
| R18/52 | scaled | 85.50% | 0.380 | 0.211 | 0.011 | 0.041 |
| R18/53 | raw | 85.60% | 0.562 | 0.240 | 0.091 | 0.045 |
| R18/53 | scaled | 85.60% | 0.389 | 0.218 | 0.020 | 0.045 |
| R18/ensemble | raw | 88.30% | 0.331 | 0.174 | 0.023 | 0.028 |
| R18/ensemble | scaled | 88.45% | 0.320 | 0.176 | 0.050 | 0.027 |

## Ensemble referral at calibration targets

| Arm | Cal. target | Scale | Eval. coverage | Acted 3-class error | Defects accepted | Good flagged | Good referral | Under referral | Over referral | Line referral | Infill referral |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M02/ensemble | 0.5 | raw | 50.85% | 3.15% | 1.13% | 1.95% | 63.42% | 37.48% | 46.55% | 46.20% | 52.10% |
| M02/ensemble | 0.7 | raw | 71.35% | 7.36% | 4.50% | 6.00% | 38.08% | 21.59% | 26.28% | 25.90% | 31.40% |
| M02/ensemble | 0.8 | raw | 80.60% | 9.12% | 6.23% | 8.85% | 26.99% | 14.69% | 16.52% | 16.00% | 22.80% |
| M02/ensemble | 0.9 | raw | 88.70% | 11.50% | 9.00% | 11.69% | 16.94% | 8.70% | 8.26% | 9.10% | 13.50% |
| M02/ensemble | 0.95 | raw | 95.35% | 14.11% | 12.00% | 15.29% | 6.90% | 4.05% | 3.00% | 3.50% | 5.80% |
| M02/ensemble | 1.0 | raw | 100.00% | 15.80% | 13.80% | 18.29% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| M02/ensemble | 0.5 | scaled | 50.85% | 2.46% | 0.83% | 1.50% | 65.97% | 35.08% | 46.40% | 46.10% | 52.20% |
| M02/ensemble | 0.7 | scaled | 71.60% | 7.05% | 4.28% | 5.85% | 38.83% | 21.44% | 24.92% | 25.30% | 31.50% |
| M02/ensemble | 0.8 | scaled | 80.85% | 9.28% | 6.53% | 8.70% | 26.69% | 14.69% | 16.07% | 16.20% | 22.10% |
| M02/ensemble | 0.9 | scaled | 90.15% | 11.87% | 9.15% | 13.04% | 13.79% | 7.65% | 8.11% | 8.30% | 11.40% |
| M02/ensemble | 0.95 | scaled | 95.65% | 14.11% | 11.78% | 15.89% | 6.75% | 4.05% | 2.25% | 3.10% | 5.60% |
| M02/ensemble | 1.0 | scaled | 100.00% | 15.45% | 13.05% | 18.59% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| M04/ensemble | 0.5 | raw | 50.05% | 3.70% | 1.28% | 2.40% | 73.01% | 33.13% | 43.69% | 45.40% | 54.50% |
| M04/ensemble | 0.7 | raw | 72.25% | 7.34% | 4.58% | 6.15% | 40.93% | 19.94% | 22.37% | 24.50% | 31.00% |
| M04/ensemble | 0.8 | raw | 82.45% | 9.28% | 6.90% | 8.55% | 26.84% | 13.34% | 12.46% | 15.20% | 19.90% |
| M04/ensemble | 0.9 | raw | 90.65% | 11.91% | 9.53% | 12.59% | 15.29% | 6.60% | 6.16% | 7.70% | 11.00% |
| M04/ensemble | 0.95 | raw | 94.65% | 13.05% | 10.43% | 15.44% | 7.80% | 4.20% | 4.05% | 4.70% | 6.00% |
| M04/ensemble | 1.0 | raw | 100.00% | 14.95% | 12.23% | 19.19% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| M04/ensemble | 0.5 | scaled | 48.50% | 3.51% | 1.13% | 2.25% | 75.41% | 32.98% | 46.10% | 47.50% | 55.50% |
| M04/ensemble | 0.7 | scaled | 71.70% | 6.56% | 3.90% | 5.70% | 41.68% | 20.69% | 22.52% | 25.00% | 31.60% |
| M04/ensemble | 0.8 | scaled | 83.90% | 10.07% | 7.65% | 9.45% | 25.34% | 11.39% | 11.56% | 13.60% | 18.60% |
| M04/ensemble | 0.9 | scaled | 91.25% | 11.95% | 9.45% | 13.04% | 13.34% | 6.15% | 6.76% | 7.00% | 10.50% |
| M04/ensemble | 0.95 | scaled | 96.10% | 13.68% | 11.10% | 16.49% | 6.30% | 1.95% | 3.45% | 2.80% | 5.00% |
| M04/ensemble | 1.0 | scaled | 100.00% | 15.10% | 12.30% | 19.49% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| R18/ensemble | 0.5 | raw | 49.70% | 1.41% | 0.38% | 1.20% | 78.86% | 22.94% | 49.10% | 45.30% | 55.30% |
| R18/ensemble | 0.7 | raw | 69.00% | 3.48% | 1.35% | 4.05% | 52.32% | 14.69% | 25.98% | 24.90% | 37.10% |
| R18/ensemble | 0.8 | raw | 78.05% | 5.12% | 2.10% | 7.35% | 36.58% | 11.54% | 17.72% | 16.90% | 27.00% |
| R18/ensemble | 0.9 | raw | 88.85% | 7.77% | 4.20% | 11.69% | 18.74% | 5.55% | 9.16% | 7.70% | 14.60% |
| R18/ensemble | 0.95 | raw | 95.15% | 9.56% | 5.33% | 15.89% | 7.80% | 3.00% | 3.75% | 3.00% | 6.70% |
| R18/ensemble | 1.0 | raw | 100.00% | 11.70% | 6.75% | 19.94% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| R18/ensemble | 0.5 | scaled | 49.30% | 1.42% | 0.30% | 1.20% | 80.81% | 22.19% | 49.10% | 46.10% | 55.30% |
| R18/ensemble | 0.7 | scaled | 68.60% | 3.13% | 1.05% | 3.90% | 54.57% | 14.84% | 24.77% | 24.70% | 38.10% |
| R18/ensemble | 0.8 | scaled | 77.50% | 4.71% | 2.10% | 6.30% | 39.13% | 11.09% | 17.27% | 17.00% | 28.00% |
| R18/ensemble | 0.9 | scaled | 89.00% | 7.58% | 3.75% | 12.14% | 18.29% | 6.00% | 8.71% | 7.70% | 14.30% |
| R18/ensemble | 0.95 | scaled | 95.00% | 9.21% | 4.88% | 15.59% | 7.50% | 3.15% | 4.35% | 3.00% | 7.00% |
| R18/ensemble | 1.0 | scaled | 100.00% | 11.55% | 6.75% | 19.94% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

Defects accepted and Good flagged divide by all examples with their respective nominal status, including referred examples in the denominator. Referral thresholds come from calibration confidence quantiles, so evaluation coverage can differ. Ensemble averaging and temperature scaling affect probability quality and do not supply independent printing-run evidence or operational safety.

[Calibration and risk–coverage curves](figures/reliability_and_risk.png) · [Seed and ensemble operating data](results/diagnostics.json)
