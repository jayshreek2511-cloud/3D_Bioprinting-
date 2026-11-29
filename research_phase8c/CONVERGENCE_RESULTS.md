# Convergence results

## Compatible Phase 8B replay

| Arm | Seed | Validation argmax matches out of 600 | Maximum absolute logit delta |
| --- | --- | --- | --- |
| M02 | 51 | 600 | 0.0 |
| M02 | 52 | 600 | 0.0 |
| M02 | 53 | 600 | 0.0 |
| R18 | 51 | 600 | 0.0 |
| R18 | 52 | 600 | 0.0 |
| R18 | 53 | 600 | 0.0 |

The replays restored the archived 360-update Adam protocol, matching draw hashes, BF16, learning rate 0.0003 and the original final validation images. The new convergence experiment uses AdamW. Therefore an improvement against the historical replay can reflect both schedule duration and optimizer recipe. Within-fit 1,440 minus 360 contrasts isolate additional updates under the same chosen recipe.

## Small comparable recipe screen

Each architecture received two seed-51 AdamW runs, then the winning recipe ran with seeds 52 and 53. Recipe a used LR 0.0001 and weight decay 0.01. Recipe b used LR 0.0003 and weight decay 0.03. Maximum validation macro F1 among 360, 720 and 1,440 updates selected the recipe. Seed 51 contributed to selection. This is shared bounded tuning rather than architecture-specific recipe optimization.

| Arm | Seed-51 best val F1 recipe a | Recipe b | Chosen | Mean val F1 at 360 | 720 | 1,440 | Per-seed selected steps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R18 | 0.872 | 0.879 | b | 0.836 | 0.872 | 0.888 | 1800, 2520, 1800 |
| M02 | 0.847 | 0.863 | b | 0.700 | 0.833 | 0.857 | 1440, 720, 1440 |
| Mobile | 0.882 | 0.896 | b | 0.881 | 0.889 | 0.895 | 720, 1440, 1440 |
| DeiT | 0.863 | 0.793 | a | 0.857 | 0.844 | 0.873 | 1440, 1800, 1440 |
| Swin | 0.917 | 0.875 | a | 0.899 | 0.913 | 0.894 | 720, 720, 360 |

## Additional updates and stopping

| Arm | Val. 720→1,440 overall gain by seed pp | Extension triggered | Last update by seed | Eval. 360→1,440 overall pp | Infill pp |
| --- | --- | --- | --- | --- | --- |
| R18 | -0.22, +2.70, +2.10 | True | 2520, 2880, 2520 | +4.85 | +4.27 |
| M02 | +0.65, -1.19, +7.71 | False | 1440, 1440, 1440 | +15.01 | +10.65 |
| Mobile | -1.33, +1.81, +1.46 | False | 1440, 1440, 1440 | +1.33 | +1.43 |
| DeiT | +4.01, +1.64, +2.82 | True | 2160, 2520, 2160 | +1.85 | +1.88 |
| Swin | -1.56, -1.28, -3.00 | False | 1440, 1440, 1440 | -0.47 | +0.37 |

The 2,880 cap was conditional. Where extension triggered, validation established early stopping every 360 updates with patience two against the prior best. The validation-selected result independently uses the highest sampled overall validation F1 per seed. Some architectures improve past 360 or select earlier checkpoints. Longer fits did not use the exposed evaluation to decide when to stop. Matched-update and selected comparisons answer different questions.

[Validation convergence curves](figures/convergence.png) · [All validation histories](results/training_histories.csv)
