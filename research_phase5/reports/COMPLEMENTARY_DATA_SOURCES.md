# Complementary synthetic sources

D01 real, D02 real + official, D03 real + generated, D04 same with width, D05 real + both synthetic sources, D06 same with width, D07 official pretraining then real, and D08 generated width pretraining then real. D08control substitutes categorical generated pretraining. D05weighted applies the ordinary categorical objective with defective classes weighted 1.6 versus Good 1.0. Each source pool has 192 eligible images; generated images use unique geometry/base views. The paired alternatives have identical sample IDs, draws and initial weights, with 150 total updates. Source and class/pattern slots are predetermined. D05–D06 hold the 12 real, 10 official and 10 generated slots per batch. Models with absent sources fill a larger share of the batch from available sources, which changes exposure. Sequential arms switch at update 76 and reset Adam.

| Arm | New real F1 ± SD | New path F1 | Palette F1 | Zoom F1 | False acceptance | False rejection | Auxiliary exposures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D01 | 0.769 ± 0.018 | 0.275 | 0.365 | 0.408 | 0.187 | 0.312 | 0.000 |
| D02 | 0.747 ± 0.020 | 0.258 | 0.222 | 0.341 | 0.205 | 0.326 | 0.000 |
| D03 | 0.723 ± 0.069 | 0.629 | 0.433 | 0.641 | 0.276 | 0.256 | 0.000 |
| D04 | 0.727 ± 0.018 | 0.703 | 0.646 | 0.628 | 0.234 | 0.330 | 1200.000 |
| D05 | 0.733 ± 0.018 | 0.652 | 0.420 | 0.615 | 0.198 | 0.368 | 0.000 |
| D06 | 0.736 ± 0.021 | 0.634 | 0.528 | 0.637 | 0.261 | 0.261 | 750.000 |
| D07 | 0.775 ± 0.011 | 0.207 | 0.264 | 0.212 | 0.226 | 0.224 | 0.000 |
| D08 | 0.752 ± 0.022 | 0.380 | 0.377 | 0.410 | 0.241 | 0.271 | 1198.000 |
| D08control | 0.748 ± 0.010 | 0.324 | 0.273 | 0.438 | 0.243 | 0.276 | 0.000 |
| D05weighted | 0.734 ± 0.039 | 0.660 | 0.420 | 0.670 | 0.154 | 0.432 | 0.000 |

D06 minus D05 on the new real evaluation cohort was +0.004 [-0.042, +0.050], 3/5 positive. D04 minus D03 was +0.004 [-0.089, +0.097], 2/5 positive and D08 minus its generated-first classification-only control was +0.004 [-0.025, +0.033], 3/5 positive. The D05–D06 comparison directly tests incremental supervision beyond inclusion of official synthetic data. It does not imply real printing-run generalization. Draw counts and unique images are stored separately.
