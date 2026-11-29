# Pattern-specific reliability

There are 150 calibration and 300 evaluation images per pattern, with equal nominal class counts. Infill accuracy is lower on each of the three individual seeds, and the ensemble preserves the difference. The original dataset publication also reported lower live infill accuracy. Within-release differences may reflect deposition overlap, label construction, history and other pattern-specific conditions. Their contributions remain unmeasured. [Kelly et al., 2025](https://doi.org/10.1002/adfm.202424553)

| Method | Pattern | Macro F1 | NLL | Error AUROC | Error AP | AURC | ECE | Median confidence correct | Median confidence incorrect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C01_max | line | 0.943 | 0.171 | 0.933 | 0.541 | 0.006 | 0.033 | 1.000 | 0.820 |
| C01_max | infill | 0.870 | 0.539 | 0.858 | 0.411 | 0.031 | 0.091 | 1.000 | 0.924 |
| C04_temperature | line | 0.943 | 0.159 | 0.936 | 0.578 | 0.006 | 0.052 | 0.959 | 0.590 |
| C04_temperature | infill | 0.870 | 0.341 | 0.853 | 0.409 | 0.032 | 0.023 | 0.952 | 0.670 |
| C05_ensemble | line | 0.980 | 0.074 | 0.936 | 0.293 | 0.002 | 0.019 | 0.999 | 0.827 |
| C05_ensemble | infill | 0.881 | 0.301 | 0.879 | 0.437 | 0.024 | 0.023 | 0.990 | 0.696 |
| pattern_temperature | line | 0.943 | 0.137 | 0.935 | 0.551 | 0.006 | 0.024 | 0.992 | 0.672 |
| pattern_temperature | infill | 0.870 | 0.351 | 0.851 | 0.405 | 0.032 | 0.056 | 0.912 | 0.621 |

Pooled temperature is 2.636. Separate temperatures are 1.830 for line and 3.235 for infill. Pattern-specific temperature improves line ECE relative to pooled scaling, while worsening infill ECE here. Pattern-specific calibration thresholds below both use probabilities from the pooled temperature. Each separate subgroup threshold has only 150 calibration images and must remain provisional, particularly at high coverage.

| Cal. target | Policy | Line coverage | Infill coverage | Line acted 3-class risk | Infill acted 3-class risk |
| --- | --- | --- | --- | --- | --- |
| 0.5 | confidence | 55.3% | 46.3% | 0.0% | 0.7% |
| 0.5 | pattern_threshold | 46.3% | 58.0% | 0.0% | 1.1% |
| 0.7 | confidence | 83.0% | 65.7% | 1.2% | 3.0% |
| 0.7 | pattern_threshold | 68.0% | 72.3% | 0.5% | 5.5% |
| 0.8 | confidence | 87.7% | 74.7% | 1.1% | 5.4% |
| 0.8 | pattern_threshold | 83.7% | 81.0% | 1.2% | 6.6% |
| 0.9 | confidence | 93.3% | 88.3% | 2.5% | 8.3% |
| 0.9 | pattern_threshold | 92.7% | 89.0% | 2.5% | 8.6% |
| 0.95 | confidence | 94.0% | 89.0% | 2.5% | 8.6% |
| 0.95 | pattern_threshold | 94.0% | 91.0% | 2.5% | 10.3% |

The relative referral change at the 80% target comes with an overall error tradeoff. Pattern metadata is available in this release and in authored simulation. Deployment requires reliable pattern metadata from the printing program plus synchronization to image timestamps. The baseline predicts from an image without being passed the pattern.
