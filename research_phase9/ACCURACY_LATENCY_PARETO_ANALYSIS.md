# Accuracy–latency Pareto analysis

Measure actual sequential batch-1 execution for standalone, ensemble, calibration-selected and random policies on 120 images, 20 per nominal pattern/class cell. Randomize policy order per image. Each evaluation decodes once, normalizes, transfers and runs the first network with synchronized host probabilities. Selective policies compute the route on those probabilities and call Swin only for escalated inputs. No oracle timing is reported. F1 refers to the full 2,000-image analysis, while measured latency and realized routing rates refer to the fixed timing panel. Archived and timed routes are compared because the batch execution can change rounding.

| Policy | Overall F1 | Infill F1 | Mean ms | Median ms | P95 ms | Timed route | Route agreement | Pareto |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R18 | 0.884 | 0.835 | 3.455 | 3.282 | 3.873 | 0.0% | 100.0% | yes |
| Mobile | 0.887 | 0.841 | 8.289 | 7.561 | 15.059 | 0.0% | 100.0% |  |
| Swin | 0.917 | 0.873 | 13.088 | 12.015 | 22.467 | 0.0% | 100.0% |  |
| R18_ensemble | 0.915 | 0.871 | 16.300 | 14.572 | 31.996 | 100.0% | 100.0% |  |
| R18_margin_10 | 0.905 | 0.865 | 5.065 | 3.335 | 14.594 | 13.3% | 100.0% | yes |
| R18_random_10 | 0.885 | 0.836 | 4.744 | 3.308 | 14.125 | 8.3% | 100.0% | yes |
| R18_entropy_20 | 0.916 | 0.875 | 6.391 | 3.424 | 15.012 | 21.7% | 100.0% | yes |
| R18_random_20 | 0.893 | 0.844 | 5.758 | 3.321 | 14.729 | 19.2% | 100.0% |  |
| R18_entropy_30 | 0.918 | 0.879 | 7.185 | 3.386 | 15.252 | 27.5% | 100.0% | yes |
| R18_random_30 | 0.895 | 0.851 | 6.567 | 3.389 | 15.226 | 24.2% | 100.0% |  |
| R18_margin_50 | 0.920 | 0.877 | 10.623 | 14.082 | 22.195 | 55.8% | 99.2% | yes |
| R18_random_50 | 0.901 | 0.856 | 9.780 | 14.012 | 15.804 | 52.5% | 100.0% |  |
| R18_confidence_75 | 0.917 | 0.874 | 13.335 | 14.420 | 23.554 | 78.3% | 100.0% |  |
| R18_random_75 | 0.907 | 0.869 | 13.428 | 14.410 | 32.246 | 73.3% | 100.0% |  |
| Mobile_ensemble | 0.925 | 0.883 | 20.802 | 18.762 | 39.874 | 100.0% | 100.0% | yes |
| Mobile_entropy_10 | 0.901 | 0.856 | 8.701 | 7.575 | 18.157 | 5.8% | 100.0% |  |
| Mobile_random_10 | 0.886 | 0.839 | 9.906 | 7.591 | 18.875 | 12.5% | 100.0% |  |
| Mobile_entropy_20 | 0.918 | 0.873 | 10.466 | 7.726 | 19.823 | 17.5% | 100.0% |  |
| Mobile_random_20 | 0.896 | 0.848 | 10.686 | 7.723 | 19.265 | 20.8% | 100.0% |  |
| Mobile_confidence_30 | 0.922 | 0.880 | 12.137 | 8.142 | 20.238 | 31.7% | 99.2% | yes |
| Mobile_random_30 | 0.893 | 0.850 | 12.706 | 7.949 | 20.206 | 38.3% | 100.0% |  |
| Mobile_confidence_50 | 0.922 | 0.877 | 14.241 | 17.473 | 21.258 | 50.0% | 100.0% |  |
| Mobile_random_50 | 0.896 | 0.851 | 13.531 | 14.600 | 19.934 | 45.8% | 100.0% |  |
| Mobile_confidence_75 | 0.918 | 0.874 | 18.334 | 18.712 | 33.420 | 80.8% | 100.0% |  |
| Mobile_random_75 | 0.908 | 0.865 | 16.984 | 18.501 | 22.020 | 73.3% | 100.0% |  |

The nominal Pareto set maximizes overall macro F1 and minimizes mean latency among measured policies. The practical tolerance screen is descriptive and was articulated after the archived-prediction analysis. It uses 20% mean saving versus Swin, at most 0.5 point overall or infill F1 loss, and at most 1 point extra defective-to-Good errors. It does not change the calibration-selected thresholds or establish noninferiority. Candidate points passing the screen are **R18_entropy_20 / R18_entropy_30**.

| Selected cascade | Paired 95% image F1 interval vs Swin, overall pp | Infill pp |
| --- | --- | --- |
| R18_margin_10 | [-2.10, -0.28] | [-2.37, +0.63] |
| R18_entropy_20 | [-0.84, +0.59] | [-0.87, +1.30] |
| R18_entropy_30 | [-0.41, +0.64] | [-0.20, +1.36] |
| R18_margin_50 | [-0.08, +0.56] | [+0.09, +0.81] |
| R18_confidence_75 | [-0.15, +0.14] | [+0.00, +0.37] |
| Mobile_entropy_10 | [-2.60, -0.55] | [-3.54, +0.12] |
| Mobile_entropy_20 | [-0.58, +0.84] | [-1.22, +1.27] |
| Mobile_confidence_30 | [+0.05, +1.03] | [-0.02, +1.55] |
| Mobile_confidence_50 | [+0.14, +0.79] | [-0.12, +0.97] |
| Mobile_confidence_75 | [+0.00, +0.25] | [+0.00, +0.29] |

These paired bootstrap intervals condition on the archived checkpoints and fixed evaluated images. The mean latency is useful for throughput comparisons, and the P95 captures escalation overhead and system jitter. Real workloads, drift and unseen printing runs are not covered.

[Measured Pareto plot](figures/accuracy_latency.png) · [Raw individual timings](results/latency_samples.csv)
