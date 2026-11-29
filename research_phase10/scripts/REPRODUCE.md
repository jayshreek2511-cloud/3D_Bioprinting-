# Reproduce or resume Phase 10

Use the original project checkout and local Phase 9 resources. The training pipeline imports the audited Phase 9 optimizer/order and snapshot code. Full natural images are read only from the SHA-verified eligible train catalogue; the Phase 10 cache carries a durable committed-row counter. If interrupted, resume with the same catalogue and config. The trainer scans the current and previous durable optimizer/RNG snapshots and skips completed valid fits.

Run these scripts with python in the project root, in order.

1. research_phase10/scripts/verify9.py reproduces the Phase 9 statistics and checks raw latency, matched random counts and route error changes.
2. research_phase10/scripts/full.py completes the paired 480,725-image natural-mixture runs under the frozen cap.
3. research_phase10/scripts/real.py prepares and trains the matched 50K and 100K source cohorts.
4. research_phase10/scripts/leakage.py reconstructs the common dHash masks from train manifests.
5. Run pwsh -NoProfile -File research_phase10/scripts/finalize.ps1 to train the full real-only reference, seal, export, score, measure latency, and package. To resume full real-only fitting alone, run python research_phase10/scripts/real.py --full-real. Run only one GPU training or timing stage at once.

The analysis can be reproduced from the share ZIP alone using NumPy, SciPy, scikit-learn and matplotlib. After extraction run policies.py, robustness.py and study.py, then reports.py. Actual timing, pixel decoding and fitting require the full workspace and local checkpoints. The official test is outside every step.

The released archive includes compact ordered natural and real-only catalogue ID lists, SHA lineage and paired-order receipts. The full relative-path-and-hash catalogue stays in Phase 9. An additional natural exposure cycle was outside the matched protocol.
