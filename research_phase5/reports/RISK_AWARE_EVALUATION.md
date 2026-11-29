# Risk-aware evaluation

Calibration and evaluation use 300 and 600 real images respectively, drawn from the official train folder outside the entire Phase 3 7,200-image fit/development assignment. They are mutually disjoint by ID and selected file/pixel hash. Each is balanced across pattern and label. The 150-update checkpoint rule is fixed, and these evaluation images do not select heads or epochs. Printing-run independence remains unknown.

Good acceptance uses its softmax score and a threshold frozen on the calibration set. False acceptance is the fraction of defective examples accepted as Good, and false rejection is the fraction of Good examples rejected. Good→Over and Good→Under remain separate multiclass diagnostics. Calibration quantiles target false rejection of 5%, 10% and 20%. Evaluation deviations are shown explicitly. A parallel calibration calculation targets defect recall of 80%, 90% and 95%. Relative false-acceptance costs 1, 2, 5 and 10 choose the minimum weighted sum of the two calibration error rates, then transfer that threshold to evaluation. The apparent reference false-rejection transfer curve is an operating-point calibration plot, and does not claim softmax probability calibration.

| Arm | FR target | Calibration FR | Evaluation FR | Evaluation false acceptance | ROC AUC | Defective AP |
| --- | --- | --- | --- | --- | --- | --- |
| B01 | 0.05 | 0.040 | 0.070 | 0.516 | 0.802 | 0.896 |
| B01 | 0.1 | 0.090 | 0.152 | 0.396 | 0.802 | 0.896 |
| B01 | 0.2 | 0.190 | 0.255 | 0.287 | 0.802 | 0.896 |
| B02 | 0.05 | 0.040 | 0.080 | 0.512 | 0.806 | 0.895 |
| B02 | 0.1 | 0.090 | 0.136 | 0.397 | 0.806 | 0.895 |
| B02 | 0.2 | 0.190 | 0.209 | 0.314 | 0.806 | 0.895 |
| D05 | 0.05 | 0.040 | 0.063 | 0.515 | 0.820 | 0.908 |
| D05 | 0.1 | 0.090 | 0.129 | 0.384 | 0.820 | 0.908 |
| D05 | 0.2 | 0.190 | 0.249 | 0.263 | 0.820 | 0.908 |
| D06 | 0.05 | 0.040 | 0.072 | 0.536 | 0.808 | 0.895 |
| D06 | 0.1 | 0.090 | 0.127 | 0.389 | 0.808 | 0.895 |
| D06 | 0.2 | 0.190 | 0.249 | 0.275 | 0.808 | 0.895 |
| D05weighted | 0.05 | 0.040 | 0.056 | 0.588 | 0.811 | 0.894 |
| D05weighted | 0.1 | 0.090 | 0.121 | 0.440 | 0.811 | 0.894 |
| D05weighted | 0.2 | 0.190 | 0.220 | 0.297 | 0.811 | 0.894 |

For the paired diagnostic below, keep same-seed arms only if achieved evaluation false rejection differs by at most three percentage points. This is a comparability check applied after thresholds were frozen. It does not tune thresholds or constitute an exact operating-point match. The last comparison tests a standard categorical model with defective class weighting and a separate calibrated threshold.

| Pair | FR target | Comparable seed pairs | Mean candidate−control false acceptance |
| --- | --- | --- | --- |
| B01→B02 | 0.05 | 4 | 0.007 |
| B01→B02 | 0.1 | 4 | -0.034 |
| B01→B02 | 0.2 | 2 | -0.051 |
| D05→D06 | 0.05 | 1 | -0.068 |
| D05→D06 | 0.1 | 2 | -0.020 |
| D05→D06 | 0.2 | 3 | -0.028 |
| D05weighted→D06 | 0.05 | 3 | 0.019 |
| D05weighted→D06 | 0.1 | 2 | 0.051 |
| D05weighted→D06 | 0.2 | 2 | 0.010 |

[Figure](../figures/risk_operating_curves.png) · [Figure](../figures/cost_operating_curves.png)
