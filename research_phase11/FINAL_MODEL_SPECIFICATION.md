# Final model specification

Swin-Tiny is the torchvision shifted-window implementation with a three-class output head. Phase 10's seed-51 standalone comparator is retained. Validation chose each model's training horizon by overall macro F1, infill macro F1 and earliest step. Seed 52 is a separate predeclared replicate. The checkpoints all use the 480,725-image eligible Phase 9 natural-mixture fit manifest with paired optimization orders. No training took place in Phase 11.

| Model and seed | Checkpoint | Validation macro F1 | Validation infill F1 | Temperature | Weight SHA-256 |
| --- | --- | --- | --- | --- | --- |
| Swin-Tiny (51) | Swin_full_51_s7512 | 97.842% | 96.688% | 1.26821397 | ede3049c27585dc9b59c38b76b5f085d9c6efaec6909126c406d54eab9158f03 |
| ResNet18 (51) | R18_full_51_s7512 | 96.681% | 94.372% | 1.02713117 | 035ef98ca7191bc33590598c663ed007bdc1503a7b4e49ef0e59ad9368fc29d8 |
| MobileNetV3-Large (51) | Mobile_full_51_s7512 | 97.340% | 96.014% | 1.11397215 | e8cd0b69e836e277eed97dc174a2e6a7fb09339c6be4e016584def7be009b848 |
| Swin-Tiny (52) | Swin_full_52_s7512 | 97.350% | 96.036% | 1.18779887 | 0425730d8ebeefbe8723e1b42a7eb9044b50878f60ba250f35cdff60bd2f7f0b |
| ResNet18 (52) | R18_full_52_s7512 | 96.197% | 93.742% | 1.06175289 | a224593508ebc6ca0c72a4ef4f46290761f24aa2e54e861efb67ceea98824648 |
| MobileNetV3-Large (52) | Mobile_full_52_s7512 | 98.341% | 97.024% | 1.41382648 | 3cdf4704e545f5c046016c2b8f0e6fe8ee4220d7b5fb645f2c2136681650ce0c |

Inputs are native 224 × 224 JPEG decoded to RGB, scaled by 255 and standardized with ImageNet RGB means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). Inference uses CUDA BF16 autocast and stores float32 logits in Good, Under, Over order. Softmax on the frozen temperature-scaled logits supplies predictive probabilities. The default classification takes the highest logit. Optional referral uses the frozen calibration confidence cutoffs.

Phase 10's full Swin-Tiny two-seed endpoint mean was 98.752%. The seed-51 standalone comparator scored 98.952% on the exposed development cohort. The seed-51 value is the relevant descriptive test–development comparison.

[Versioned lock and cutoff values](FINAL_TEST_LOCK.json) · [Lock digest](FINAL_TEST_LOCK.sha256)
