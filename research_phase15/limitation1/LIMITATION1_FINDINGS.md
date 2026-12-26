# CNN–Transformer feature fusion
Status — COMPLETED for new feature-mixing experiments; PARTIALLY COMPLETED for historical replication. No Phase 13 hybrid source or trained checkpoint was found in the inspected workspace. Its original implementation could not be validated or reproduced.

The new models use frozen ImageNet MobileNetV3-Large features (960 × 7 × 7). The 4 × 4 arm uses adaptive pooling. Static mixing and attention share the same projection, normalization, feed-forward structure and spatial grid. The static mixer uses learned token mixing. See scripts/models.py for exact operations. The separate pretrained Swin-block trial projects CNN features to 96 channels and uses the first two Swin blocks. Loading the original weights does not establish feature compatibility.

```mermaid
flowchart LR
 A[224 × 224 image] --> B[Frozen MobileNetV3 features]
 B --> C[Adaptive pooling 4 × 4 or 7 × 7]
 C --> D[Projection and spatial tokens]
 D --> E[Static mixing or attention]
 E --> F[Pooling and quality classifier]
```

Three seeds, 151–153, 100 AdamW updates, batch 32, learning rate 0.001. Training uses the same 2,000 balanced real images and identical per-seed sampled indices. Evaluation uses 2,000 real development images. Scores below are mean and sample SD across training seeds, not independent test datasets.

| Method | Group | Mean F1 % | Seed SD (pp) | Seed F1 % |
| --- | --- | --- | --- | --- |
| attention 4 | all | 88.764 | 1.461 | 87.217 / 90.121 / 88.953 |
| attention 4 | infill | 84.050 | 1.322 | 82.769 / 85.409 / 83.973 |
| attention 4 | line | 93.412 | 1.657 | 91.592 / 94.834 / 93.808 |
| attention 7 | all | 87.376 | 1.220 | 85.971 / 87.990 / 88.167 |
| attention 7 | infill | 81.206 | 1.462 | 79.617 / 82.495 / 81.506 |
| attention 7 | line | 93.356 | 1.250 | 92.059 / 93.454 / 94.554 |
| pooled | all | 85.947 | 1.279 | 84.840 / 85.655 / 87.347 |
| pooled | infill | 80.737 | 3.094 | 77.166 / 82.449 / 82.597 |
| pooled | line | 91.074 | 1.957 | 92.317 / 88.819 / 92.087 |
| static 4 | all | 87.148 | 2.149 | 84.742 / 87.826 / 88.876 |
| static 4 | infill | 82.601 | 1.499 | 80.895 / 83.708 / 83.200 |
| static 4 | line | 91.639 | 3.002 | 88.495 / 91.949 / 94.474 |
| static 7 | all | 86.509 | 3.214 | 82.798 / 88.405 / 88.325 |
| static 7 | infill | 81.696 | 2.690 | 78.589 / 83.245 / 83.254 |
| static 7 | line | 91.278 | 3.807 | 86.883 / 93.564 / 93.387 |

## Pretrained versus random Swin blocks
| pretrained | Mean F1 % | Seed SD (pp) | Seed F1 % |
| --- | --- | --- | --- |
| False | 88.646 | 0.446 | 88.848 / 88.135 / 88.954 |
| True | 88.395 | 1.247 | 89.107 / 89.124 / 86.955 |

## Trainable backbone ablation
A smaller, separate 500/120 train/development protocol used 50 updates, batch 16. See backbone_ablation.csv for per-seed metrics and latency. Frozen features performed better in all three seeds; this short-budget comparison cannot establish the eventual performance of fine-tuning.

## Reference and efficiency
The historical frozen Swin, MobileNet and ResNet development F1 values were 98.952%, 98.700% and 97.650%, respectively, under a different full-data, 7,512-update protocol. These are contextual references only. A matched-budget MobileNet standalone classifier was trained on frozen features; see mobile_standalone.csv and mobile_standalone.json. Matched-budget Swin retraining was NOT EXECUTED. architecture_latency.csv contains batch-one synchronized GPU timings for the backbone plus randomly initialized heads, 20 warmups and 100 repetitions. They measure architecture cost, not the trained frozen Swin reference.

The best mean overall new head was attention at 4 × 4. Finer 7 × 7 attention did not improve mean F1. Attention at 4 × 4 exceeded static mixing in mean overall and infill F1, but the small seed count, fixed short budget and related images limit inference. These experiments do not establish superiority over standalone Swin-Tiny or MobileNetV3.

## Matched MobileNet standalone

The pretrained classifier was trained with a new final layer, using frozen features and the same 100 updates and 2,000 images.

| Group | Mean F1 % | Seed SD (pp) | Seed F1 % |
| --- | --- | --- | --- |
| all | 88.567 | 2.495 | 85.715 / 89.647 / 90.341 |
| line | 93.312 | 2.278 | 90.692 / 94.427 / 94.818 |
| infill | 83.782 | 2.791 | 80.608 / 84.888 / 85.851 |

Architecture and gradient checks are in architecture_audit.json.
