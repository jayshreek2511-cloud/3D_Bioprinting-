# Transformer experiment inventory

The archive contains two Phase 3 Transformer treatments and one Phase 4 Transformer treatment. Related controls are listed. Searches covered project scripts, configurations, checkpoints, results and phase reports. The public authors' saliency notebook uses CNN attribution methods. Historical attribution images and the Phase 7 ensemble do not add model-level attention experiments. The Phase 5 replay module contains copied H02 and H03 branches. Its executed records are E01/E02 and B–G controls, with no archived Phase 5 H-head fit. Phases 6–7 reuse B06. No confirmed runs used intermediate attention, genuine cross-attention, windowed attention, separate attention pooling, or a non-attention spatial token mixer.

| ID | Backbone / head | Pretraining | Image input | Feature map | Spatial tokens / embed | Heads / depth / FFN |
| --- | --- | --- | --- | --- | --- | --- |
| B01 | Custom CNN | scratch | 128 | 128×16×16 | 0 / n/a | 0 / 0 / n/a |
| B02 | ResNet18 full tune | torchvision ImageNet | 128 | 512×4×4 | 0 / n/a | 0 / 0 / n/a |
| B03 | DINOv2 ViT-S/14 | official LVD-142M | 128 → 126 | 384×9×9 (patch grid) | 81 / 384 | 6 / 12 / 1536 |
| B04 | Small CNN + Transformer | scratch | 128 | 64×8×8 | 64 / 64 | 4 / 2 / 128 |
| H01 | ResNet18 global pooling | torchvision ImageNet | 128 | 512×4×4 | 0 / n/a | 0 / 0 / n/a |
| H02 | ResNet18 + final Transformer | torchvision ImageNet | 128 | 512×4×4 | 16 / 128 | 4 / 1 / 256 |
| H03 | ResNet18 + pooled residual MLP | torchvision ImageNet | 128 | 512×4×4 | 0 / 128 pooled feature | 0 / 0 / 512 hidden channel MLP |

B03 has 81 spatial tokens plus the CLS token, a 384-dimensional embedding, and pretrained interpolated learned absolute positions. The feature cache stores only final CLS vectors. B04 and H02 use learned absolute positions sized to the training grid, full attention, pre-normalization, dropout 0.1, default Transformer feed-forward ReLU, and post-encoder mean pooling. H03 averages spatially before a channel projection and 128→512→128 residual GELU MLP. It has no operation across spatial tokens. H02 uses a classifier after token mean. H01 is a linear classifier after final global average pooling.

| ID | Total parameters | Requires grad | Active trainable | Adam LR | Updates 42 / 43 / 44 |
| --- | --- | --- | --- | --- | --- |
| B01 | 4,288,067 | 4,288,067 | 4,288,067 | 0.001 | 282 282 282 |
| B02 | 11,178,051 | 11,178,051 | 11,178,051 | 0.0003 | 282 235 282 |
| B03 | 22,057,731 | 1,155 | 1,155 | 0.001 | 282 282 282 |
| B04 | 113,715 | 113,715 | 113,715 | 0.001 | 282 282 282 |
| H01 | 11,258,895 | 11,258,895 | 11,178,051 | 0.0003 | 360 360 360 |
| H02 | 11,459,474 | 11,459,474 | 11,377,091 | 0.0003 | 360 360 360 |
| H03 | 11,456,658 | 11,456,658 | 11,374,275 | 0.0003 | 360 360 360 |

H-model totals include unused auxiliary heads left in the shared class. Although registered trainable, they receive no classification gradient. Active H01/H02/H03 heads have 1,539 / 200,579 / 197,763 parameters, plus the common 11,176,512-parameter backbone. B03 archives count only the fitted head. The total includes the verified 22,056,576-parameter frozen encoder. The original B06 is a long-budget single CNN and is the basis of the later ensemble reference.

| ID | Official mixed | Real | Official synthetic | Line mixed | Infill mixed | Real line | Real infill |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B01 | 0.717 | 0.756 | 0.678 | 0.691 | 0.743 | 0.748 | 0.763 |
| B02 | 0.848 | 0.915 | 0.781 | 0.863 | 0.832 | 0.958 | 0.872 |
| B03 | 0.766 | 0.846 | 0.686 | 0.782 | 0.751 | 0.900 | 0.792 |
| B04 | 0.732 | 0.763 | 0.694 | 0.709 | 0.755 | 0.745 | 0.781 |
| H01 | 0.844 | 0.911 | 0.777 | 0.863 | 0.826 | 0.959 | 0.863 |
| H02 | 0.843 | 0.913 | 0.771 | 0.861 | 0.824 | 0.945 | 0.880 |
| H03 | 0.826 | 0.908 | 0.741 | 0.835 | 0.816 | 0.948 | 0.868 |

All fits use the Phase 3 official-train manifest of 6,000 fit images and seeds 42–44. Phase 3 evaluates development macro F1 every epoch, with an epoch cap of six, batch 128 and patience three. Phase 4 H uses batch 64 and 360 fixed updates, selects the best real-development macro F1 at 30-step intervals, and also reports held, authored Phase 3 renders. The H artifact suffix “synthetic” is a generic tag. Samples included equal-sized eligible official real and official synthetic pools. The logged source exposure counts are in the run ledger. H combined-domain and cross-strata official results were reconstructed from compatible inference, since only aggregate cohort JSONs were saved.

The 21-row run ledger records both provenance and per-seed selection checkpoints. The per-class CSV includes F1, precision, recall and directed errors. Archived authored-simulation aggregates are separate from official synthetic classifications. An upstream checksum is recorded in the prior baseline report for each public pretrained weight. H sampler digests are absent from these historical result files. Numerical comparisons never assume unavailable per-draw logs.

[Experiment CSV](results/experiment_inventory.csv) · [Run ledger](results/run_inventory.csv) · [Per-class metrics](results/subgroup_metrics.csv) · [Archived authored-render metrics](results/archived_render_metrics.csv)
