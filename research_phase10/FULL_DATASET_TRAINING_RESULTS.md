# Full eligible natural-mixture results

The Phase 9 catalogue contains **480,725** eligible train images after decode and protected/exact-group exclusions. The borrowed Phase 9 streaming runner used native SHA-checked JPEGs decoded to a restartable disk-backed cache. Physical reads are sorted within a minibatch and restored to the original paired order. Every first-cycle schedule reaches all **480,725 unique IDs**. The last of 7,512 batches adds 43 wrap exposures, for 480,768 presentations. There were two paired seeds, 51 and 52, across all three models. Receipts are [seed 51](manifests/full_order_51.json) and [seed 52](manifests/full_order_52.json). The official test was never opened.

| Arm | Measured early seconds/update | Six-fit bound in hours | Val-selected steps | Wall seconds per fit | Max allocated MiB |
| --- | --- | --- | --- | --- | --- |
| R18 | 0.038 | 0.478 | 7512/7512 | 327.366/328.261 | 1038.747 |
| Mobile | 0.123 | 1.537 | 7512/7512 | 501.435/500.003 | 1574.709 |
| Swin | 0.087 | 1.087 | 7512/7512 | 696.994/694.960 | 4810.887 |

The estimate comes from the retained first 180 training updates for each backbone, including checkpoint and streaming overhead. All were below 24 GPU-hours. Training used the Phase 9 BF16, native 224 px and AdamW recipes with batch size 64 and verified checkpoints. No additional exposure cycle was run. Checkpoints at 1,440, 2,880 and 7,512 were scored, and validation chose the separate selected column.

| Arm | Horizon | Overall macro F1 | Line | Infill |
| --- | --- | --- | --- | --- |
| R18 | 1440 | 0.950 | 0.968 | 0.932 |
| R18 | 2880 | 0.955 | 0.970 | 0.939 |
| R18 | 7512 | 0.974 | 0.984 | 0.964 |
| R18 | selected | 0.974 | 0.984 | 0.964 |
| R18 | balanced_100k_2160 | 0.958 | 0.977 | 0.938 |
| Mobile | 1440 | 0.954 | 0.968 | 0.939 |
| Mobile | 2880 | 0.971 | 0.991 | 0.952 |
| Mobile | 7512 | 0.986 | 0.995 | 0.978 |
| Mobile | selected | 0.986 | 0.995 | 0.978 |
| Mobile | balanced_100k_2160 | 0.967 | 0.986 | 0.947 |
| Swin | 1440 | 0.963 | 0.976 | 0.951 |
| Swin | 2880 | 0.978 | 0.988 | 0.967 |
| Swin | 7512 | 0.988 | 0.995 | 0.981 |
| Swin | selected | 0.988 | 0.995 | 0.981 |
| Swin | balanced_100k_2160 | 0.970 | 0.990 | 0.951 |

| Arm | Full 7,512 minus balanced 100K 2,160 | Seed 51 pp | Seed 52 pp | Mean pp | Descriptive seed interval |
| --- | --- | --- | --- | --- | --- |
| R18 | all | +1.72 | +1.58 | +1.65 | [+0.75, +2.55] |
| R18 | line | +0.99 | +0.32 | +0.66 | [-3.59, +4.91] |
| R18 | infill | +2.45 | +2.83 | +2.64 | [+0.19, +5.08] |
| Mobile | all | +2.00 | +1.92 | +1.96 | [+1.42, +2.50] |
| Mobile | line | +1.51 | +0.20 | +0.86 | [-7.45, +9.16] |
| Mobile | infill | +2.49 | +3.66 | +3.07 | [-4.34, +10.48] |
| Swin | all | +2.10 | +1.30 | +1.70 | [-3.40, +6.81] |
| Swin | line | +0.60 | +0.20 | +0.40 | [-2.14, +2.94] |
| Swin | infill | +3.61 | +2.39 | +3.00 | [-4.70, +10.70] |

Natural and balanced training differ in source/class proportions, unique-image count and update exposure. The direct comparison is not a pure dataset-size effect. The full-cycle figure shows within-natural-roster progress as optimizer exposure grows. All results concern the same previously exposed 2,000 release-train evaluation files with unknown run provenance.

[Full exposure curve](figures/full_exposure.png) · [Per-checkpoint class and direction metrics](results/checkpoint_metrics.csv)
