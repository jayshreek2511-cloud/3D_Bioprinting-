# Selective policy comparison

Policies accept Good, flag a defect, or refer. For ranked policies, score thresholds are quantiles fitted on calibration. The ensemble provides the class decisions for all policies except the fixed seed-42 confidence comparison. Asymmetric decisions use separate Good probability thresholds for acceptance and flagging. The grid first meets the calibration coverage target with the minimum qualifying accepted-or-flagged count, then minimizes the specified false-acceptance and Good-flag cost. Defect subtype is assigned by the larger Under or Over probability when flagged. Targets are fixed at 50%, 70%, 80%, 90% and 95%. The ensemble no-referral baseline has 100% coverage and 6.8% binary error.

| Cal. target | Policy | Eval. coverage | Acted binary risk | Acted 3-class risk | Defects accepted | Good flagged | Good flagged or referred |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 50.0% | confidence | 49.3% | 0.3% | 0.3% | 0.2% | 0.0% | 80.5% |
| 50.0% | ensemble_confidence | 54.0% | 0.0% | 0.0% | 0.0% | 0.0% | 64.0% |
| 50.0% | distribution | 51.0% | 1.0% | 1.0% | 0.5% | 0.5% | 67.0% |
| 50.0% | stability | 52.5% | 0.6% | 0.6% | 0.0% | 1.0% | 69.0% |
| 50.0% | combined | 53.7% | 0.0% | 0.0% | 0.0% | 0.0% | 64.5% |
| 50.0% | equal_weight | 50.5% | 0.0% | 0.0% | 0.0% | 0.0% | 62.5% |
| 50.0% | asymmetric | 53.8% | 0.0% | 0.0% | 0.0% | 0.0% | 59.0% |
| 70.0% | confidence | 74.2% | 1.8% | 1.8% | 0.5% | 3.0% | 45.0% |
| 70.0% | ensemble_confidence | 71.7% | 0.7% | 0.7% | 0.8% | 0.0% | 47.0% |
| 70.0% | distribution | 74.2% | 2.2% | 2.2% | 1.8% | 1.5% | 36.5% |
| 70.0% | stability | 71.3% | 2.3% | 2.3% | 1.5% | 2.0% | 46.0% |
| 70.0% | combined | 72.0% | 0.7% | 0.7% | 0.8% | 0.0% | 47.5% |
| 70.0% | equal_weight | 71.2% | 0.9% | 0.9% | 0.8% | 0.5% | 44.5% |
| 70.0% | asymmetric | 72.5% | 0.9% | 0.9% | 0.0% | 2.0% | 59.0% |
| 80.0% | confidence | 80.2% | 3.1% | 3.1% | 1.2% | 5.0% | 37.0% |
| 80.0% | ensemble_confidence | 80.3% | 1.9% | 1.9% | 1.8% | 1.0% | 34.5% |
| 80.0% | distribution | 82.3% | 3.0% | 3.2% | 2.5% | 2.5% | 28.5% |
| 80.0% | stability | 82.8% | 4.4% | 4.4% | 3.5% | 4.0% | 31.5% |
| 80.0% | combined | 80.2% | 1.9% | 1.9% | 1.8% | 1.0% | 34.5% |
| 80.0% | equal_weight | 80.7% | 2.3% | 2.3% | 2.0% | 1.5% | 32.0% |
| 80.0% | asymmetric | 80.2% | 2.7% | 2.9% | 0.0% | 6.5% | 52.0% |
| 90.0% | confidence | 90.5% | 5.0% | 5.2% | 3.0% | 7.5% | 23.0% |
| 90.0% | ensemble_confidence | 91.3% | 4.0% | 4.2% | 3.5% | 4.0% | 18.5% |
| 90.0% | distribution | 91.3% | 5.5% | 5.7% | 5.0% | 5.0% | 17.5% |
| 90.0% | stability | 91.2% | 5.3% | 5.5% | 4.2% | 6.0% | 18.5% |
| 90.0% | combined | 90.5% | 3.5% | 3.7% | 3.0% | 3.5% | 19.0% |
| 90.0% | equal_weight | 89.2% | 4.5% | 4.7% | 4.0% | 4.0% | 22.5% |
| 90.0% | asymmetric | 90.0% | 3.9% | 4.1% | 2.0% | 6.5% | 27.5% |
| 95.0% | confidence | 93.0% | 6.1% | 6.3% | 3.5% | 10.0% | 20.5% |
| 95.0% | ensemble_confidence | 96.8% | 5.9% | 6.0% | 5.5% | 6.0% | 12.0% |
| 95.0% | distribution | 97.0% | 6.5% | 6.7% | 5.5% | 8.0% | 12.0% |
| 95.0% | stability | 94.7% | 5.6% | 5.8% | 4.5% | 7.0% | 13.5% |
| 95.0% | combined | 96.2% | 5.2% | 5.4% | 4.8% | 5.5% | 12.0% |
| 95.0% | equal_weight | 94.8% | 5.1% | 5.3% | 4.2% | 6.0% | 13.5% |
| 95.0% | asymmetric | 93.3% | 5.2% | 5.4% | 3.0% | 8.5% | 22.5% |

Defects accepted divides by all 400 nominal defect images. Good flagged and Good flagged or referred divide by all 200 nominal Good images. Referral is one minus coverage. The class-specific coverage at the 80% calibration target follows. Coverage by class, pattern and referral are retained for every target in the JSON.

| Policy | Good coverage | Under coverage | Over coverage | Referral |
| --- | --- | --- | --- | --- |
| confidence | 68.0% | 85.5% | 87.0% | 19.8% |
| ensemble_confidence | 66.5% | 87.0% | 87.5% | 19.7% |
| distribution | 74.0% | 86.0% | 87.0% | 17.7% |
| stability | 72.5% | 89.5% | 86.5% | 17.2% |
| combined | 66.5% | 86.5% | 87.5% | 19.8% |
| equal_weight | 69.5% | 86.5% | 86.0% | 19.3% |
| asymmetric | 54.5% | 92.5% | 93.5% | 19.8% |

## Retrospective matched coverage diagnostic

These ranks enforce the same acted count in evaluation and use no evaluation labels to construct the rank. They describe comparative curves, distinct from calibration-locked operating thresholds.

| Matched coverage | Single confidence | Ensemble confidence | Distribution | Stability | Combined | Equal weight |
| --- | --- | --- | --- | --- | --- | --- |
| 50.0% | 0.3% | 0.0% | 1.0% | 0.7% | 0.0% | 0.0% |
| 70.0% | 1.2% | 0.7% | 1.4% | 2.1% | 0.7% | 1.0% |
| 80.0% | 3.1% | 1.9% | 2.9% | 3.8% | 1.7% | 2.3% |
| 90.0% | 4.8% | 3.7% | 5.4% | 5.0% | 3.5% | 4.4% |
| 95.0% | 7.2% | 5.1% | 6.7% | 5.8% | 5.1% | 5.1% |

At 80% matched coverage the combined-minus-ensemble binary risk difference was -0.21 percentage points. A 500-draw paired image bootstrap within pattern and nominal class gave a 95% descriptive interval of -0.42 to +0.53 points. It conditions on locked score fits and does not capture run clustering, calibration variability or independent deployment.

## Hypothetical cost sensitivity

Loss uses a hypothetical weight times the fraction of defects accepted plus the fraction of Good flagged. Referral has no monetary interpretation here. Different referral workloads are shown as achieved coverage. The table gives the asymmetric policy refit at the 80% calibration target for each weight. All costs and target settings are in the JSON.

| Defect cost weight | Coverage | Binary risk | Defects accepted | Good flagged |
| --- | --- | --- | --- | --- |
| 1 | 81.0% | 2.7% | 0.8% | 5.0% |
| 2 | 81.0% | 2.7% | 0.8% | 5.0% |
| 5 | 80.2% | 2.7% | 0.0% | 6.5% |
| 10 | 80.2% | 2.7% | 0.0% | 6.5% |

Zero observed defects accepted for an asymmetric setting is a count in this provisional nominally labeled cohort. It gives no assurance of operating safety. The asymmetric policy increases Good flags and changes which class is referred.

[Risk–coverage curves](figures/risk_coverage.png) · [Calibration-locked operating points](figures/policy_operating_points.png)
