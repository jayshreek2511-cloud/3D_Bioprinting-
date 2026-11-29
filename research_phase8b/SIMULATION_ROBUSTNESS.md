# Controlled simulation robustness

The Phase 5 frozen snapshot has 107 geometry states and 321 renders from 19 held bakes. Reuse the base, same-geometry held palette, and +15% focal-length zoom images. Bilinear input resizing from the archived 128 px renders to model-compatible 224 px is common to every arm. The resize does not add geometric detail. Evaluate the validation-selected M02, its same-grid static control M04, and full R18 at all three primary seeds.

| Arm | Pattern | Intervention | Image-seed pairs | Base nominal agreement | Intervention agreement | Class flips | Mean JS (nats) | Confidence change pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M02 | line | held_palette | 168 | 51.19% | 40.48% | 30.36% | 0.1247 | -0.83 |
| M02 | line | zoom | 168 | 51.19% | 55.36% | 19.05% | 0.0511 | -2.20 |
| M02 | infill | held_palette | 153 | 53.59% | 52.94% | 32.68% | 0.1395 | +1.84 |
| M02 | infill | zoom | 153 | 53.59% | 51.63% | 33.33% | 0.1064 | +2.28 |
| M04 | line | held_palette | 168 | 34.52% | 32.14% | 4.17% | 0.0222 | -2.41 |
| M04 | line | zoom | 168 | 34.52% | 49.40% | 28.57% | 0.0971 | -5.19 |
| M04 | infill | held_palette | 153 | 40.52% | 41.83% | 32.03% | 0.1088 | +4.62 |
| M04 | infill | zoom | 153 | 40.52% | 56.21% | 35.95% | 0.1107 | +2.84 |
| R18 | line | held_palette | 168 | 42.86% | 39.29% | 17.26% | 0.0406 | +2.92 |
| R18 | line | zoom | 168 | 42.86% | 55.95% | 20.24% | 0.0473 | -1.31 |
| R18 | infill | held_palette | 153 | 35.29% | 36.60% | 14.38% | 0.0387 | +0.91 |
| R18 | infill | zoom | 153 | 35.29% | 46.41% | 16.34% | 0.0461 | -4.09 |

Palette preserves world geometry and image projection. Zoom preserves world geometry and changes the projection. A constant prediction can have low divergence and poor nominal agreement. Image-seed pairs reuse the same underlying meshes, and bake-level results remain separate.

| Model | Seed | Measured geometries | Bakes | Base width/bore vs ordinal score Spearman | Zoom Δ width/bore vs Δ ordinal score Spearman |
| --- | --- | --- | --- | --- | --- |
| M02 | 51 | 56 | 10 | 0.575 | -0.190 |
| M02 | 52 | 56 | 10 | 0.526 | -0.236 |
| M02 | 53 | 56 | 10 | 0.594 | -0.077 |
| M04 | 51 | 56 | 10 | 0.383 | 0.029 |
| M04 | 52 | 56 | 10 | 0.467 | -0.235 |
| M04 | 53 | 56 | 10 | 0.170 | 0.028 |
| R18 | 51 | 56 | 10 | 0.592 | 0.129 |
| R18 | 52 | 56 | 10 | 0.673 | -0.187 |
| R18 | 53 | 56 | 10 | 0.546 | 0.186 |

The ordinal score is P(Over) minus P(Under). The ratio has projection validation on the eligible simulated subset. Spearman values are descriptive, can reflect nominal class or trajectory, and do not establish physical sensitivity. Zoom ratio changes are small and partly reflect measurement/projection error. No new dataset or extended simulation was generated. No claim about actual physical deposition follows from agreement with command class.

[Matched interventions](results/simulator_interventions.csv) · [Bake-level summaries](results/simulator_bake_summary.csv)
