# Preliminary baseline comparison

All models used the same 6,000/1,200 frozen image assignment, 128 × 128 image resize, 128-image updates, six-epoch cap, and patience three on development macro F1. Each model ran seeds 42, 43 and 44. CUDA AMP was used when training on the GPU. This is a screening budget.

| Model | Three-seed development macro F1, mean ± sample SD | Mean real development F1 | Measured run time across seeds |
|---|---:|---:|---:|
| B01 custom CNN port | 0.717 ± 0.010 | 0.756 | 11.8 s |
| B02 pretrained ResNet18, full fine-tuning | 0.848 ± 0.009 | 0.915 | 50.8 s |
| B03 frozen DINOv2 ViT-S/14 with linear head | 0.766 ± 0.011 | 0.846 | 3.6 s including the first cached-feature extraction |
| B04 small CNN with two Transformer blocks | 0.732 ± 0.024 | 0.763 | 11.1 s |

B01 is a PyTorch architectural port with the same three convolution blocks and dense/dropout head. B02 used torchvision ImageNet initialization (SHA-256 f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec). B03 used a 22,056,576-parameter frozen encoder, a 1,155-parameter linear head, and 126 × 126 inputs so the patch grid divides evenly. Official encoder SHA-256 b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9 and source commit 7764ea0f912e53c92e82eb78a2a1631e92725fc8 were used. B02 and B03 applied ImageNet normalization. B02 used Adam 0.0003 and the other models Adam 0.001. Python 3.12.10, PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128 ran on RTX PRO 4500 Blackwell (32,623 MiB and driver 596.51). [ResNet18 weights documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) · [DINOv2 source and weights](https://github.com/facebookresearch/dinov2)

B02 seed 42 scored 0.851 macro F1 before candidate removal and 0.851 afterward (rounded). Good→Over was 6.75% of Good and Defective→Good was 11.5% of combined defective examples. The best preliminary result combines representation, initialization, normalization and optimization effects. Architecture causality, run-independent precision and a final method choice remain unresolved. The result CSV provides accuracy, macro F1, balanced accuracy, all per-class precision and recall, confusion matrices, error rates, subgroup results and times. Local checkpoints preserve the best parameters and optimizer state.
