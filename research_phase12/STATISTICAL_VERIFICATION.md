# Statistical verification

All specified primary values matched the frozen Phase 11 records at their stated precision. A clean extraction of the Phase 11 bundle reproduced classification, statistics and reliability byte for byte. Timing statistics were also reproduced from the Phase 11 archive receipt.

| Endpoint | Verified value | Source record |
| --- | --- | --- |
| Official test images | 122380 | [classification.json](../research_phase11/results/classification.json) /Swin_51/released/all/n |
| Accuracy | 95.375 | [classification.json](../research_phase11/results/classification.json) /Swin_51/released/all/accuracy |
| Macro F1 | 95.240 | [classification.json](../research_phase11/results/classification.json) /Swin_51/released/all/macro_f1 |
| Macro F1 image-level interval | 95.118–95.369 | [statistics.json](../research_phase11/results/statistics.json) /released/all/primary_intervals/macro_f1 |
| Eligible fit | 480725 | [../FINAL_TEST_LOCK.json](../research_phase11/results/../FINAL_TEST_LOCK.json) /training/n |
| real | 96.519 | [classification.json](../research_phase11/results/classification.json) /Swin_51/released/real/macro_f1 |
| synthetic | 89.197 | [classification.json](../research_phase11/results/classification.json) /Swin_51/released/synthetic/macro_f1 |
| real_line | 98.391 | [classification.json](../research_phase11/results/classification.json) /Swin_51/released/real_line/macro_f1 |
| real_infill | 96.096 | [classification.json](../research_phase11/results/classification.json) /Swin_51/released/real_infill/macro_f1 |
| synthetic_line | 90.813 | [classification.json](../research_phase11/results/classification.json) /Swin_51/released/synthetic_line/macro_f1 |
| synthetic_infill | 87.199 | [classification.json](../research_phase11/results/classification.json) /Swin_51/released/synthetic_infill/macro_f1 |
| Paired difference R18_51 | 0.777 | [statistics.json](../research_phase11/results/statistics.json) /released/all/paired/R18_51/macro_f1/point |
| Paired difference Mobile_51 | 0.308 | [statistics.json](../research_phase11/results/statistics.json) /released/all/paired/Mobile_51/macro_f1/point |
| Exact-filtered macro F1 | 95.235 | [classification.json](../research_phase11/results/classification.json) /Swin_51/exact_filtered/all/macro_f1 |
| Strict dHash macro F1 | 93.540 | [classification.json](../research_phase11/results/classification.json) /Swin_51/dhash_gt_6/all/macro_f1 |
| Development minus test macro F1 | 3.712 | [../FINAL_TEST_LOCK.json](../research_phase11/results/../FINAL_TEST_LOCK.json) /baseline_development/Swin_seed51_macro_f1 minus classification.json /Swin_51/released/all/macro_f1 |
| Frozen ECE | 0.00523 | [reliability.json](../research_phase11/results/reliability.json) /Swin_51/released/all/ece |
| Error detection AUROC | 0.90441 | [reliability.json](../research_phase11/results/reliability.json) /Swin_51/released/all/error_detection_auroc |
| Automatic coverage at calibration target | 55.438 | [reliability.json](../research_phase11/results/reliability.json) /Swin_51/released/all/referral/0.8 |

## Historical labels and discrepancies

- 98.8% is the two-seed full-roster development mean. 98.952% is the seed-51 standalone development macro F1. Neither is official-test accuracy.
- Phase 9 validation-selected balanced 100K Swin macro F1 was 97.0% at archived precision. The matched 2,160-update Phase 10 two-seed reference is a separate record.
- The earlier public CNN archive supports 352/480 correct and 0.7348 macro F1 on a historical subset. The unverified 70.44% claim is excluded.
- The Phase 4 pooled MLP lacked spatial mixing equivalence. Phase 8B uses the corrected same-grid control.
- The 95% official-test image interval and the paired 97.5% comparator intervals describe different targets. Full-scale seed replication remains descriptive.
- A primary macro F1 estimate is not the same quantity as accuracy. Exact-group filtering and strict dHash filtering change the denominator and must be shown separately.

[Archived replay receipt](verification/archive_replay.json)
