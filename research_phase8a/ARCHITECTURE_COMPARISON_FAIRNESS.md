# Architecture comparison fairness

| Matching axis | Phase 3 B01–B04 screen | Phase 4 H01–H03 controlled comparison |
| --- | --- | --- |
| Training data and cohort | Shared 6,000 fit, 1,200 development, with equal eligible domain/pattern/class cells. | Same fit universe and common 600 real checkpoint-selection IDs. Synthetic results and real subgroups are separate. |
| Pretraining | Scratch B01/B04, fully tuned ImageNet B02, and frozen self-supervised DINOv2 B03. | Identical ImageNet ResNet18 initialization with full fine-tuning and newly initialized heads. |
| Transforms | Common RGB cache. DINO resize to 126 and ImageNet normalization, B02 ImageNet normalization, B01/B04 RGB divided by 255. No online augmentation in these arms. | Same ImageNet-normalized 128 px inputs. H branches have no online augmentation. H02 has built-in dropout. |
| Sampling and class balance | Same strata and seeds, and without-replacement epoch passes. Random streams depend on model initialization. No archived order hashes. | Same seed and separate Python RNG selecting 64 from the same pool. Direct source audit yields the same draws by construction. Logs match aggregate exposure and unique seen. Per-step hash was unavailable in the historical JSON. No batch-level class quota. |
| Budget | Common cap of 282 updates, with B02 seed 43 stopping after 235. B03 updates the linear head only. | Exactly 360 updates per arm. Shared Adam LR 0.0003, shared loss, 30-update selection cadence and nominally identical sample budget. |
| Hyperparameters | B02 uses LR 0.0003 and others 0.001. No matched tuning or parameter budget. | Shared LR and budget. No independent head-specific tuning. Best checkpoints vary across arms. |
| Capacity and spatial access | B01 has 4.29M parameters, B04 0.114M, B02 11.18M. B03 fits 1,155 atop a 22.06M frozen encoder. Spatial path differs in all four arms. | Backbone matching is strong. H02 and H03 active heads are within 1.4% in parameters. H01 is a smaller reference. Only H02 receives the 4 × 4 grid directly. |
| Replication | Seeds 42–44. Checkpoint selection and reporting use the same official development cohort. | Seeds 42–44. Real development selects checkpoints and supplies the reported real comparisons. |

**Interpretation.** B03 answers how a frozen DINOv2 linear probe compares with these practical recipes. B04 answers how the tested lightweight scratch hybrid behaves. Neither comparison isolates an intrinsic CNN-versus-Transformer effect. H02 is a credible negative result for a robust overall real macro F1 advantage of the tested coarse final-layer head. Its paired interval still contains gains and harms, so equivalence is unresolved. H03 matches capacity but pools before its MLP, leaving preservation of spatial layout and content-dependent mixing confounded.

B04 reached its best development score at the six-epoch cap for all three seeds. H02 selected the final checkpoint in two of three seeds. These facts identify sensitivity to the chosen budget as a live question. The logs cannot establish that longer training would improve attention relative to equally extended controls. The main unresolved design issue is that H02 only compared a 4 × 4 spatial grid with pooled representations. A discriminating follow-up should give the attention and non-attention heads the same local grid and optimization budget.

The archived batch-64 warmed CUDA forward medians were 2.52 ms for H01, 2.83 ms for H02 and 2.34 ms for H03. These measurements are GPU forward time only. They do not compare isolated attention latency or deployment throughput.
