# Reproducibility findings

COMPLETED checkpoint integrity, strict loading and finite smoke inference for the three seed-51 models. checkpoints.json records file sizes and hashes. Swin SHA-256 matches the frozen lock. environment.json records software, GPU, free disk, Git status and relevant environment variables.

The saved official predictions reproduce 95.375% accuracy and 95.240% macro F1 on 122,380 images exactly to the stored precision. This is a recalculation. Full official inference was not rerun. The Phase 15 fusion metrics were recalculated from 45 saved confusion records with maximum F1 discrepancy 0.0. Training was not replayed because the original head weights and per-image predictions were not saved. Temperature scaling and ECE were recalculated from the saved logits, reproducing temperature 1.248144 and scaled ECE 0.472%.

## Phase 14 FP32 replay

| Model | Saved F1 % | Replay F1 % | Saved mean / P95 ms | Replay mean / P95 ms |
| --- | --- | --- | --- | --- |
| Swin_51 | 100.000 | 100.000 | 9.508 / 10.562 | 13.307 / 20.422 |
| Mobile_51 | 99.129 | 99.129 | 4.530 / 5.083 | 5.990 / 10.124 |
| R18_51 | 97.456 | 97.456 | 1.774 / 3.286 | 1.895 / 2.476 |

The same 120-image panel, 20 warmups and three batch-one passes were used. Timings are synchronized resident-input model-forward measurements. They are approximate, sensitive to device load and execution context. The replay reproduced panel F1. Timing values differ, particularly Swin P95. Other precision modes and training are not replayed.

## Provenance

The source is Kelly et al. dataset v1 at Zenodo, 610,696 released images. The eligible full fit contains 480,725 unique images. The real-only roster contains 322,543. The released test contains 122,380 images and was previously examined. Stored catalogue hashes were used for full overlap checks. Source-file SHA-256 was independently checked for the 180 stress-panel images. No physical-run identifiers were recovered. See provenance.json and release_counts.csv. The original archive was not downloaded again.

An initial serialization error in the recalculation script was corrected and the checks rerun successfully. No prior research files were changed.
