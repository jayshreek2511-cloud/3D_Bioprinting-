# Controlled simulation stress tests

The existing Phase 5 holdout has 107 geometry states across 19 bakes and four trajectory families. Each state has base, held palette and zoom views. The Phase 4 strong classifier was trained on official real and synthetic images. Its performance on these authored renders is a controlled transfer diagnostic. The table uses seed 42. Phase and trajectory rows use only base images. Label agreement is against nominal commands. Projected geometry and step timing are separate variables.

| Grouping | Slice | Images | Nominal agreement | Mean top probability | Wrong at ≥0.90 | Entropy |
| --- | --- | --- | --- | --- | --- | --- |
| appearance | base | 107 | 35.5% | 90.6% | 39 | 0.228 |
| appearance | held_palette | 107 | 36.4% | 90.5% | 34 | 0.234 |
| appearance | zoom | 107 | 44.9% | 86.2% | 21 | 0.317 |
| phases | falling | 12 | 83.3% | 94.6% | 0 | 0.146 |
| phases | pre_step | 7 | 57.1% | 90.9% | 1 | 0.189 |
| phases | rising | 16 | 0.0% | 78.0% | 7 | 0.473 |
| phases | steady | 72 | 33.3% | 92.7% | 31 | 0.191 |
| trajectories | arc | 28 | 35.7% | 89.2% | 8 | 0.273 |
| trajectories | parallel_tight | 28 | 35.7% | 94.7% | 13 | 0.149 |
| trajectories | parallel_wide | 23 | 30.4% | 92.8% | 10 | 0.213 |
| trajectories | straight | 28 | 39.3% | 86.0% | 8 | 0.274 |

| Intervention | Matched meshes | Class flips | Agreement change (pp) | Confidence change (pp) |
| --- | --- | --- | --- | --- |
| held_palette | 107 | 20 | +0.9 | -0.1 |
| zoom | 107 | 26 | +9.3 | -4.4 |

| Seed | Base agreement | Base confidence | Confidence-based shift AUROC |
| --- | --- | --- | --- |
| 42 | 35.5% | 90.6% | 0.789 |
| 43 | 37.4% | 83.9% | 0.762 |
| 44 | 40.2% | 91.1% | 0.855 |

The shift AUROC treats the 107 base renders as one known shifted domain and the 600 real images as the comparison domain, with higher uncertainty used to flag shift. This is descriptive and cannot establish detection on new real domains. Raw confidence remained much higher than nominal agreement on these renders. Zoom reduced confidence while improving nominal agreement in this cohort. The rising and falling post-step mixtures have different command labels, paths, time since change and bake counts. Falling already excludes the late parallel-wide bake from the original freeze. These factors prevent a causal attribution to transition direction. Steady states can also produce confident errors. The per-image table includes nominal labels, frames since step, bake, and trajectory, and the JSON includes bake-level aggregates.

[Summary figure](../figures/simulation_stress.png) · [Per-render audit](../results/simulation_per_image.csv)
