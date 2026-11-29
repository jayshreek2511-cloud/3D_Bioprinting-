# Data-source ablation

Each source contributed one fixed 192-image pool, with 32 examples per pattern/class stratum. Generated samples used one base view per distinct geometry, with no appearance copies counted as additional geometry. Every variant made 120 updates of 32 images (3,840 exposures). Concurrent mixtures keep the same real pool where applicable. Sequential variants use 60 synthetic and 60 real updates, with Adam reset at the source boundary. Development checkpoint selection uses the same 600 real images from the official train folder.

| Condition | Unique eligible pool | Three-seed provisional real macro F1 |
|---|---:|---:|
| C01 real only | 192 | 0.762 |
| C02 official synthetic only | 192 | 0.511 |
| C03 Phase 3 generated only | 192 | 0.329 |
| C04 real + official synthetic | 384 | 0.794 |
| C05 real + generated synthetic | 384 | 0.754 |
| C06 official synthetic then real | 192 + 192 | 0.784 |
| C07 generated synthetic then real | 192 + 192 | 0.758 |
| C08 real + both synthetic sources | 576 | 0.767 |

The image-count-controlled single-source arms favor real over either synthetic source. At equal combined pool size, C04 exceeds C05. In a stricter 192-unique-image screen, replacing some real inputs with official synthetic, generated synthetic, or both produced F1 0.715, 0.699 and 0.667 respectively. These arms intentionally reduce the count of real images, so they test substitution rather than supplementation. The full eligible-pool comparison controls updates and retains the real subset, with different actual exposure fractions for concurrent mixtures. All exact source IDs, per-run source exposures and unique draws are available.

Official synthetic images helped at this low real-data budget when added alongside the fixed real pool. New generated images improved synthetic-geometry fit and failed to establish an incremental provisional real classification benefit in these comparisons. C05 had lower defective→Good error than C04 under this checkpoint rule (approximately 0.120 versus 0.156), alongside poorer Good→Over discrimination (0.318 versus 0.198). That tradeoff merits assessment with a predeclared error cost and independent data.
