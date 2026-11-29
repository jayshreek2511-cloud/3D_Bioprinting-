# Data-efficiency screen

Nested stratified pools of 48, 96, 192, 384, 768 and 1,536 distinct real images are recorded. The evaluated budgets are 96, 192 and 768. Each crosses three frozen subset-selection seeds with two paired optimizer seeds. EFF02 is real plus official synthetic, EFF05 adds generated categorical data alongside official synthetic, and EFF06 adds valid generated width supervision to EFF05. Each 150-update condition keeps the same eligible real pool at its size. EFF05/EFF06 draw hashes match exactly. EFF02 uses a larger real share because it has two sources. Repeated exposures are not counted as independent images.

| Real pool | Arm | Macro F1 ± SD | Line F1 | Infill F1 | Good/Under/Over recall | False acceptance | False rejection | Seconds | Mean within-subset seed range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 96 | EFF02 | 0.727 ± 0.023 | 0.786 | 0.665 | 0.615/0.757/0.805 | 0.194 | 0.385 | 10.468 | 0.029 |
| 96 | EFF05 | 0.707 ± 0.024 | 0.740 | 0.672 | 0.543/0.790/0.804 | 0.177 | 0.457 | 10.361 | 0.035 |
| 96 | EFF06 | 0.708 ± 0.034 | 0.754 | 0.659 | 0.644/0.718/0.755 | 0.234 | 0.356 | 11.160 | 0.037 |
| 192 | EFF02 | 0.736 ± 0.025 | 0.784 | 0.688 | 0.609/0.813/0.793 | 0.176 | 0.391 | 10.395 | 0.039 |
| 192 | EFF05 | 0.745 ± 0.011 | 0.797 | 0.691 | 0.585/0.794/0.865 | 0.151 | 0.415 | 10.450 | 0.015 |
| 192 | EFF06 | 0.740 ± 0.027 | 0.793 | 0.686 | 0.646/0.802/0.777 | 0.196 | 0.354 | 10.806 | 0.033 |
| 768 | EFF02 | 0.792 ± 0.027 | 0.858 | 0.726 | 0.729/0.787/0.861 | 0.167 | 0.271 | 7.309 | 0.030 |
| 768 | EFF05 | 0.788 ± 0.015 | 0.846 | 0.730 | 0.624/0.889/0.865 | 0.111 | 0.376 | 7.287 | 0.017 |
| 768 | EFF06 | 0.772 ± 0.042 | 0.818 | 0.726 | 0.651/0.897/0.778 | 0.152 | 0.349 | 6.853 | 0.045 |

The seed-range column summarizes optimizer variability within each subset. The next table separates the subset means of the paired contrast from between-run variation. Subsets come from the same real training pool and share images with one another. The descriptive mixed-seed t interval does not estimate between-run variation.

| Budget | Width minus matched categorical [descriptive interval] | Paired mean within each subset seed |
| --- | --- | --- |
| 96 | +0.000 [-0.052, +0.053], 2/6 positive | -0.005, -0.035, +0.042 |
| 192 | -0.005 [-0.043, +0.033], 3/6 positive | -0.034, -0.002, +0.020 |
| 768 | -0.015 [-0.064, +0.033], 1/6 positive | -0.039, -0.015, +0.008 |

The additional 48, 384 and 1,536 budgets remain frozen but untrained in this screen. Establishing label efficiency requires a consistent benefit at multiple budgets and sufficient run-level replication. The provisional numbers are suitable for choosing a later study design. [Figure](../figures/data_efficiency.png)
