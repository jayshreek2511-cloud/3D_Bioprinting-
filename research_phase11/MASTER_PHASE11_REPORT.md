# Master Phase 11 report

Standalone Swin-Tiny seed 51 recorded **95.375% accuracy** and **95.240% macro F1** on 122,380 readable official test images. After excluding exact duplicate groups, it scored **95.372% accuracy** and **95.235% macro F1** on 122,290 images. The primary test macro F1 differed from the exposed seed-51 development result by -3.712 percentage points.

1. The frozen primary official-test estimate is 95.375% accuracy and 95.240% macro F1. The overall F1 95% image-level interval is [95.118%, 95.369%].
2. Pooled line macro F1 was 95.402%, and pooled infill was 94.955%. Real line reached 98.391% and real infill 96.096%. All real scored 96.519%, and all synthetic 89.197%. The change from development also reflects the different domain, class and pattern composition of the released test.
3. ResNet18 (51) comparison +0.777 pp, 97.5% CI [+0.660, +0.905], supports Swin superiority under the predefined criterion. MobileNetV3-Large (51) comparison +0.308 pp, 97.5% CI [+0.187, +0.429], supports Swin superiority under the predefined criterion.
4. Exact exclusion changed macro F1 by -0.005 pp. Perceptual filtering is more stringent and descriptive. The dHash 3/4/6 macro F1 sequence is 94.476%, 94.084%, 93.540%.
5. Frozen scaling yielded ECE 0.00523, error AUROC 0.90441 and AP 0.36617. The 80% calibration target referred 54,535 images on the test, with 55.438% achieved automatic coverage.
6. The strongest contributions combine matched analyses, data scaling and source control with this frozen release-test benchmark. Established attention, cascades and deferral ideas provide the prior context.
7. Independent print-run performance, observed defect accuracy, cross-equipment/material transfer and closed-loop safety remain unsupported.

| Released subgroup | N | Swin-Tiny (51) macro F1 | ResNet18 (51) macro F1 | MobileNetV3-Large (51) macro F1 |
| --- | --- | --- | --- | --- |
| real_line | 15,459 | 98.391% | 98.204% | 98.710% |
| real_infill | 66,915 | 96.096% | 95.297% | 95.473% |
| synthetic_line | 22,323 | 90.813% | 90.737% | 92.190% |
| synthetic_infill | 17,683 | 87.199% | 84.219% | 85.332% |

- [Final Model Specification](FINAL_MODEL_SPECIFICATION.md)
- [Official Test Integrity Audit](OFFICIAL_TEST_INTEGRITY_AUDIT.md)
- [Final Classification Results](FINAL_CLASSIFICATION_RESULTS.md)
- [Subgroup Analysis](SUBGROUP_ANALYSIS.md)
- [Statistical Comparison](STATISTICAL_COMPARISON.md)
- [Final Reliability Report](FINAL_RELIABILITY_REPORT.md)
- [Computational Performance](COMPUTATIONAL_PERFORMANCE.md)
- [Research Contributions](RESEARCH_CONTRIBUTIONS.md)
- [Limitations And Unsupported Claims](LIMITATIONS_AND_UNSUPPORTED_CLAIMS.md)
- [Paper Results Tables](PAPER_RESULTS_TABLES.md)
- [Executive Summary For Chatgpt](EXECUTIVE_SUMMARY_FOR_CHATGPT.md)
