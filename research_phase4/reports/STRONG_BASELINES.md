# Strong pretrained baseline replication

All arms used the immutable Phase 3 official-train manifest with 6,000 fit and 1,200 provisional development images, 128 px RGB and ImageNet normalization, batch size 128, three seeds 42–44, and validation macro F1. We verified the original public torchvision ResNet18 weight hash before loading. Adam learning rate was 0.0003 for pretrained conditions and 0.001 for scratch. The longer cap was 30 epochs with patience five. Frozen BatchNorm blocks stayed in evaluation mode. B05 trained layer4 and the classifier. B02 and B06 denote the same long full-fine-tuning run, since no separate treatment would distinguish them. B01 reports its unchanged first six epochs and exactly replicates the three Phase 3 scores.

| Arm | Overall macro F1 mean ± SD | Real subgroup macro F1 | Mean optimizer updates | Trainable parameters | Mean measured train/eval time |
|---|---:|---:|---:|---:|---:|
| B01 original budget | 0.848 ± 0.009 | 0.915 | 282 | 11,178,051 | 17.1 s |
| B02/B06 longer full fine-tuning | 0.861 ± 0.011 | 0.921 | 674 | 11,178,051 | 40.5 s |
| B03 random initialization | 0.691 ± 0.084 | 0.729 | 752 | 11,178,051 | 45.7 s |
| B04 frozen backbone | 0.737 ± 0.010 | 0.834 | 1,191 | 1,539 | 14.6 s |
| B05 partial fine-tuning | 0.842 ± 0.003 | 0.908 | 658 | 8,395,267 | 16.3 s |

The paired overall differences B06−B01 were positive on seeds 42 and 44 and zero on seed 43. Real F1 decreased on seed 42 and increased on seed 44. Raw JSON includes per-class precision and recall, Good→Over, defective→Good, overall and subgroup confusion matrices, development timing and dHash sensitivity. These scores measure image-level development. Initialization and operator schedule affect the comparison with scratch. This test uses one network architecture and supports full fine-tuning as the Phase 4 reference configuration, with a modest mean benefit from continued optimization.
