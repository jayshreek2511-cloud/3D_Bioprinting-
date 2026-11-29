# Phase 3 implementation audit

The audit used the stored per-epoch curves, saved best checkpoints, both training scripts and the renderer/configuration. All previous artifacts were accessed read-only.

| Item | Verified implementation |
|---|---|
| Labels | Classifier indices are Good 0, Under 1, Over 2. Ordinal ranks are 1, 0, 2 in that index order. The cumulative logits are constrained to decrease. Actual ordinal semantics are commanded amount. |
| Pixels | Official inputs were resized to 128 px. The small CNN used RGB divided by 255 for both rendered and provisional real images. Pretrained ResNet18 used ImageNet normalization. DINO used a 126 px patch-compatible input and pretrained normalization. Cross-backbone preprocessing differs as expected. |
| Geometry | Width used the first eligible middle/near/far station and Smooth L1 after division by 30. Local coverage already lies in [0,1]. Projected masks were averaged onto a 16 × 16 target and used with BCE. Phase 3 width eligibility came from projected contours, without real human validation. |
| Optimizer and composition | Each 251-state epoch drew two views per state using batches of at most 32 states. That produced 502 exposures and eight updates per epoch. At 12 epochs there were 6,024 views and 96 updates. Fit label counts were 68 Under, 72 Good, 111 Over. The 148 held states had 40 Under, 42 Good and 66 Over. |
| Pair and split | Base/color partners were joined by bake/frame and verified against identical world mesh and projection. Duplicate geometry was removed within each held/fit condition. A/B fit and C development shared the authored path and differed in FLIP ratio. Real transfer used 600 provisional official-train images and never selected checkpoints. |
| Selection and shape | Best held-base macro F1 determined the checkpoint. Effective rank uses centered singular-value entropy and is reported with per-dimension scale and cosine distances. Scalar or angular contraction can occur despite nonzero centered rank. |

## Gradients and convergence

The new FP32 replay used one fixed 32-image batch at the saved seed-42 checkpoints. Weighted gradient norms at the last shared convolution included width 0.026 versus classification 0.426, mask 0.016 versus 0.511, and consistency 0.00035 versus classification 0.585. Raw width and mask losses in those probes were 0.0016 and 0.0806 respectively. These are post-hoc gradients and cannot reconstruct gradient contributions earlier in the failed runs. The very small consistency gradient at the selected checkpoint is consistent with the already contracted embedding.

Phase 4 independently reproduced all three original seeds for base, ordinary augmentation, controlled color and full-embedding consistency. Both controlled arms again predicted Over throughout the held checkpoints at 96 updates. A matched seed-42 extension to 288 updates produced held-base macro F1 0.846 base, 0.797 mask, 0.787 controlled, and 0.812 paired. The controlled methods learned beyond the initial budget. Their corresponding real provisional F1 remained 0.245, 0.275, 0.218 and 0.231. Phase 3's early failure therefore mixed slow optimization and a contracted, nondiscriminative embedding. More steps alone did not recover transfer. Low held-palette scores in several longer runs strengthen the evidence of a domain/style limitation. The fixed-seed longer extension cannot estimate seed-level variability.

All replay and extension outputs are retained in Phase 4. Objective gradients in the new pretrained experiments were recorded on a shared convolution at early, midpoint and final updates.
