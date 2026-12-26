# Phase 15 — Research report

## Objectives and evidence
This phase tested spatial CNN feature fusion, synthetic-to-real domain adaptation and uncertainty under distribution shift. Earlier work found the hybrid weaker than standalone models, mixed synthetic training weaker than real-only training, and confidence thresholds that transferred poorly. This is exploratory development research. The official test was examined in earlier phases and was not used for Phase 15 selection.

## Protocol and audit
The frozen Swin-Tiny checkpoint SHA-256 was verified as ede3049c27585dc9b59c38b76b5f085d9c6efaec6909126c406d54eab9158f03. The historical Phase 11 evaluation reported 95.375% accuracy and 95.240% macro F1 on 122,380 images. Those figures are historical, with no new official-test evaluation.

The new balanced real training pool contains 2,000 images. Separate real validation and calibration sets contain 600 each, and real development evaluation contains 2,000. Synthetic training and development contain 1,000 and 600 images respectively. Identity, file hash and decoded hash overlap checks passed for these partitions. The official-test identity and byte hashes were checked for overlap. See split_audit.json and split_perceptual_proximity.csv. Perceptual similarity remains possible and physical print-run IDs were unavailable. No claim of run-level independence is justified.

Seeds 151–153 were used for training. Primary heads used 100 AdamW updates, batch 32, learning rate 0.001, with replacement sampling (3,200 sample exposures per seed). Features were frozen ImageNet MobileNetV3-Large outputs. Fixed settings were evaluated without official-test selection. Synthetic development examples came from the historical training pool, held out from the new head fits.

## Execution status
| Experiment | Status | Evidence |
| --- | --- | --- |
| Checkpoint, split and environment audit | COMPLETED | audit.json, split_audit.json, environment.json |
| Historical Phase 13 hybrid | INSUFFICIENT EVIDENCE | Source and trained checkpoint not found |
| Spatial static/attention fusion and pooled control | COMPLETED | limitation1/results.json |
| Pretrained versus random Swin blocks | COMPLETED | limitation1/swin_block_results.json |
| Frozen versus trainable backbone | COMPLETED | limitation1/backbone_ablation.csv |
| Matched-budget MobileNet standalone classifier | COMPLETED | limitation1/mobile_standalone.csv |
| Matched-budget standalone Swin retraining | NOT EXECUTED | Historical reference uses a different budget |
| Real-only, mixed, DANN and auxiliary controls | COMPLETED | limitation2/results.json |
| Domain-weight sensitivity | COMPLETED | limitation2/weight_ablation.json |
| Saved-logit calibration, abstention and conformal sets | COMPLETED | limitation3/ and simulation/ |
| Physical-run held-out and operational validation | NOT EXECUTED | Run IDs and independent physical validation unavailable |
| Peak GPU utilization and memory profiling | PARTIALLY COMPLETED | GPU snapshot and runtimes recorded; no peak trace |

No training failure was observed in the completed runs. The initial split audit was corrected before final feature extraction. The missing historical hybrid limits replication.

## Baseline context
Frozen historical development F1 was 98.952% for Swin, 98.700% for MobileNet and 97.650% for ResNet-18 on the 2,000-image development roster. These full-data models used 7,512 updates and mixed training. They are not a controlled comparison with the new 100-update heads. See frozen_development_reference.csv.

## Spatial fusion and ablations
The 4 × 4 attention head achieved 88.764% mean macro F1, versus 87.148% for spatial static mixing and 85.947% for pooled features. At 7 × 7 attention reached 87.376%. The attention-minus-static 4 × 4 difference was positive in each seed, with mean +1.616 percentage points overall and +1.449 on infill. Finer attention underperformed 4 × 4 in all three seeds. This supports further controlled investigation, with limited evidence from three training runs. Pretrained Swin blocks averaged 88.395% versus 88.646% for random blocks. The small-budget backbone fine-tuning ablation performed worse than freezing. See limitation1/LIMITATION1_FINDINGS.md for seed scores, subgroup results and limitations.

## Synthetic-to-real adaptation
Real-full achieved 88.464% mean real F1, real-fixed 87.200%, ordinary mixed 85.158%, auxiliary 85.442%, and DANN at weight 0.1 84.016%. Real-infill means were 82.697%, 81.607%, 79.053%, 80.038% and 77.620% respectively. DANN did not improve real-domain performance under these conditions. Additional domain weights 0.01 and 1.0 averaged 85.480% and 82.177%. Reduced real exposure and feature suppression are plausible explanations, not established causal mechanisms. Fixed-total and fixed-real-pool comparisons differ in real exposure. Synthetic-domain and classwise metrics are in the underlying tables.

## Uncertainty and policy
The frozen model's temperature was 1.248144, fitted on 300 calibration examples. A separate 300 fitted thresholds and conformal quantiles. Real development ECE fell from 0.6846% to 0.4725%, NLL from 0.038376 to 0.036667, with unchanged 98.950% accuracy and 98.952% F1. The paired image-bootstrap interval for NLL change includes zero. The 80% confidence target transferred to 79.30% coverage, with 2 errors among 1,586 accepted predictions. Real marginal conformal coverage was 89.9% and 95.6% at nominal 90% and 95%. On the separate 321-image synthetic simulation, marginal coverage was 13.396% and 26.790%. Exchangeability is required for conformal guarantees and is not supported across this shift. No operational safety claim is made.

## Statistical uncertainty and evidence
Seed SDs describe optimization variability on a shared development set. They are not confidence intervals across independent datasets. paired_seed_contrasts.csv reports paired seed differences and their sample SD and range. The NLL bootstrap assumes independent images and a fixed temperature; related images may make the interval too narrow. Confusion counts are exported as *_confusion.csv. Individual JSON records contain per-class precision, recall and balanced accuracy; CSVs contain accuracy, F1 and training exposure information.

## Resources and reproducibility
The NVIDIA RTX PRO 4500 Blackwell ran CUDA 12.8, PyTorch 2.11.0+cu128 and TorchVision 0.26.0+cu128. Feature extraction took about 20.24 seconds and the primary head training loop about 7.95 seconds, excluding setup and other experiments. Additional runtimes are recorded in the protocol JSON files. GPU snapshot data are post-run measurements. Peak memory and time-resolved GPU utilization were not captured. See README.md for commands and prerequisites.

## Conclusions and remaining limitations
Spatial attention at 4 × 4 merits further study with matched full-backbone training and independent run-level splits. The experiments do not demonstrate a gain over the historical standalone Swin model. Domain adaptation did not improve real-image performance in the tested frozen-feature setting. Calibration improved descriptive real-domain scores, but did not guarantee transfer to synthetic images. The historical Phase 13 implementation remains unverified. Before publication, independently validate on new print runs, report group-aware uncertainty, examine domain-specific errors and measure deployment latency on the intended hardware. No manuscripts or prior results were modified.

## Matched MobileNet standalone

| Group | Mean F1 % | Seed SD (pp) | Seed F1 % |
| --- | --- | --- | --- |
| all | 88.567 | 2.495 | 85.715 / 89.647 / 90.341 |
| line | 93.312 | 2.278 | 90.692 / 94.427 / 94.818 |
| infill | 83.782 | 2.791 | 80.608 / 84.888 / 85.851 |

The classifier used the same real training images and update budget with frozen MobileNet features. The full frozen Swin reference remains unmatched.
