# Phase 11 progress

- Reviewed the Phase 10 methodology decision, reserved-test protocol, advancement analysis and frozen training protocol. The retained primary model is standalone Swin-Tiny.
- Froze the seed-51 method, all six checkpoint hashes and calibration-only operating points before opening official test images.
- Verified 122,380 readable released images. The duplicate policy excludes 90 images, including 44 with a cross-partition match.

## Frozen results

- Checkpoint selection and calibration were locked before official test access.
- Audited all local test images, scored the six frozen checkpoints and completed the paired image-level analysis, reliability, subgroup and leakage sensitivity tables.
- Independently extracted the staged share archive and reproduced the classification, statistical and reliability ledgers byte for byte. Recomputed the timing percentiles from recorded trials.
- Archived the resulting analysis. No checkpoint, threshold, preprocessing or model selection changed after test access.
