# Master Phase 8C report

**Swin cleared the practical classification and subset gates on the exposed cohort. Keep R18 as the reporting benchmark and weigh the measured compute and reliability trade-off before external deployment.**

| Arm | Selected recipe | Selected updates by seed | Overall F1 | Line F1 | Infill F1 |
| --- | --- | --- | --- | --- | --- |
| R18 | b | 1800, 2520, 1800 | 0.887 | 0.927 | 0.848 |
| M02 | b | 1440, 720, 1440 | 0.854 | 0.899 | 0.809 |
| Mobile | b | 720, 1440, 1440 | 0.906 | 0.953 | 0.860 |
| DeiT | a | 1440, 1800, 1440 | 0.878 | 0.940 | 0.817 |
| Swin | a | 720, 720, 360 | 0.917 | 0.964 | 0.870 |

Results are three-seed means on the 2,000 real images previously opened in Phase 8B. Use them as exposed development comparisons. Phase 8C matched data order at 360, 720 and 1,440 steps, separated validation-based convergence, and measured compact-model costs. The analysis used separate 600-image validation and calibration partitions. The official reserved test was untouched. Available weights passed strict verification, and no architecture was silently substituted.

There are 70 fit histories including compatible replays, the two-recipe screens and paired efficiency fits. Summed timed pipelines were approximately 1.195 hours against the 12 GPU-hour soft budget. These times include validation and checkpoint writes. Initial DNS failures were recovered through the authorized weight download. The study requires no physical printer or reviewers, and does not establish printing-run generalization.

[Frozen protocol](FROZEN_PROTOCOL.md) · [Progress](PHASE8C_PROGRESS.md)

- [Pretraining audit](PRETRAINING_AUDIT.md)
- [Convergence](CONVERGENCE_RESULTS.md)
- [Matched pretrained comparison](PRETRAINED_ARCHITECTURE_COMPARISON.md)
- [Compact models](COMPACT_MODEL_COMPARISON.md)
- [Data efficiency](DATA_EFFICIENCY_RESULTS.md)
- [Reliability and Blender interventions](RELIABILITY_RESULTS.md)
- [Final architecture decision](FINAL_ARCHITECTURE_DECISION.md)
- [Publication significance](PUBLICATION_SIGNIFICANCE.md)
- [Executive handoff](EXECUTIVE_SUMMARY_FOR_CHATGPT.md)
