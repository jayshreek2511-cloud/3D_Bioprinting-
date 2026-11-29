# Pattern reliability

Each pattern has 150 calibration and 300 evaluation images. Observed label mechanisms and independent run assignments remain unverified. Full-coverage three-class ensemble accuracy was 98.0% for line and 88.0% for infill. The same direction holds for seed 42. Lower accuracy and preferential referral can both contribute to an operating gap.

| Model | Pattern | Score | Error AUROC | Error AP | AURC |
| --- | --- | --- | --- | --- | --- |
| seed42 | line | msp | 0.934 | 0.541 | 0.006 |
| seed42 | line | stability | 0.929 | 0.416 | 0.006 |
| seed42 | line | knn5 | 0.870 | 0.272 | 0.010 |
| seed42 | line | confidence_distribution_stability_disagreement | 0.954 | 0.624 | 0.005 |
| seed42 | infill | msp | 0.858 | 0.411 | 0.031 |
| seed42 | infill | stability | 0.854 | 0.392 | 0.032 |
| seed42 | infill | knn5 | 0.834 | 0.356 | 0.034 |
| seed42 | infill | confidence_distribution_stability_disagreement | 0.877 | 0.443 | 0.027 |
| ensemble | line | msp | 0.936 | 0.293 | 0.002 |
| ensemble | line | stability | 0.899 | 0.101 | 0.002 |
| ensemble | line | knn5 | 0.873 | 0.173 | 0.003 |
| ensemble | line | confidence_stability | 0.932 | 0.287 | 0.002 |
| ensemble | infill | msp | 0.879 | 0.437 | 0.024 |
| ensemble | infill | stability | 0.783 | 0.325 | 0.040 |
| ensemble | infill | knn5 | 0.809 | 0.278 | 0.036 |
| ensemble | infill | confidence_stability | 0.878 | 0.432 | 0.024 |

| Calibration target | Policy | Threshold fit | Line coverage | Line binary risk | Infill coverage | Infill binary risk |
| --- | --- | --- | --- | --- | --- | --- |
| 50.0% | ensemble_confidence | pooled | 71.0% | 0.0% | 37.0% | 0.0% |
| 50.0% | ensemble_confidence | per pattern | 47.0% | 0.0% | 51.3% | 0.0% |
| 50.0% | combined | pooled | 71.0% | 0.0% | 36.3% | 0.0% |
| 50.0% | combined | per pattern | 46.7% | 0.0% | 52.0% | 0.6% |
| 70.0% | ensemble_confidence | pooled | 83.3% | 0.0% | 60.0% | 1.7% |
| 70.0% | ensemble_confidence | per pattern | 75.3% | 0.0% | 68.7% | 2.4% |
| 70.0% | combined | pooled | 83.0% | 0.0% | 61.0% | 1.6% |
| 70.0% | combined | per pattern | 74.3% | 0.0% | 68.3% | 2.9% |
| 80.0% | ensemble_confidence | pooled | 89.7% | 0.7% | 71.0% | 3.3% |
| 80.0% | ensemble_confidence | per pattern | 81.3% | 0.0% | 75.7% | 3.5% |
| 80.0% | combined | pooled | 89.3% | 0.7% | 71.0% | 3.3% |
| 80.0% | combined | per pattern | 82.0% | 0.0% | 74.7% | 3.1% |
| 90.0% | ensemble_confidence | pooled | 96.0% | 1.4% | 86.7% | 6.9% |
| 90.0% | ensemble_confidence | per pattern | 96.0% | 1.4% | 84.3% | 6.3% |
| 90.0% | combined | pooled | 96.0% | 1.4% | 85.0% | 5.9% |
| 90.0% | combined | per pattern | 96.0% | 1.4% | 84.3% | 5.9% |
| 95.0% | ensemble_confidence | pooled | 98.0% | 1.7% | 95.7% | 10.1% |
| 95.0% | ensemble_confidence | per pattern | 98.0% | 1.7% | 95.7% | 10.1% |
| 95.0% | combined | pooled | 98.0% | 1.7% | 94.3% | 8.8% |
| 95.0% | combined | per pattern | 98.0% | 1.7% | 95.7% | 10.1% |

For the 80% retrospective within-pattern match, ensemble confidence gives 0.0% binary risk on line and 5.0% on infill. The selected combination gives 0.0% and 5.4%. Conditioning means separate calibration quantiles rather than retraining. It redistributes the referral workload and did not establish a robust gain. Line has only six three-class ensemble errors at full coverage, so subgroup error ranking metrics are unstable. The dataset supplies pattern labels, and a deployment would require the print program synchronized to frame timestamps. These subgroup diagnostics do not establish that the tested uncertainty signals explain the underlying pattern performance gap.
