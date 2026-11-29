# Master Phase 10 report

**Retain Swin as the strongest validation-selected full-data standalone reference. CACT did not clear the primary gate.** Primary 0.989 overall and 0.985 infill versus Swin 0.990 and 0.985.

All six full natural-mixture fits reached all **480,725** eligible images. Four full real-only fits each reached **322,543** unique images. The 22 new fits used 1.67 GPU-active wall hours for their measured training loops, against the 24-hour soft budget. That excludes offline cache building and separate inference. The validation-selected seed-51 reference was Swin. The primary operating policy was specified once before new scoring. The prespecified operating policy did not pass all exposed-development gates. The exposure, source, calibration and latency studies use the same development release with separate validation/calibration inputs.

## Reproduced Phase 9 reference

| 2K-trained archived route | Overall F1 | Infill F1 | Corrected | New errors | Measured mean ms |
| --- | --- | --- | --- | --- | --- |
| R18_entropy_20 | 0.916 | 0.875 | 85 | 21 | 6.391 |
| R18_entropy_30 | 0.918 | 0.879 | 98 | 29 | 7.185 |

Those archived policies used 2K-trained checkpoints. They do not establish that routing preserves performance for 100K or full-data checkpoints. The 50K source comparison reuses Phase 9 balanced artifacts. The 100K real-only test adds a class/pattern-matched companion mixture while retaining the prior fully balanced 100K reference.

[Progress](PHASE10_PROGRESS.md) · [Frozen protocol](FROZEN_PROTOCOL.md)

- [Full natural training](FULL_DATASET_TRAINING_RESULTS.md)
- [Real-only source contrasts](REAL_ONLY_TRAINING_RESULTS.md)
- [Large-data cascade](LARGE_DATA_CASCADE_RESULTS.md)
- [Routing and fusion](ROUTING_AND_FUSION_ABLATIONS.md)
- [Noninferiority](NONINFERIORITY_ANALYSIS.md)
- [Reliability and referral](RELIABILITY_AND_REFERRAL.md)
- [Measured latency](MEASURED_LATENCY_REPORT.md)
- [Robustness and leakage](ROBUSTNESS_AND_LEAKAGE_SENSITIVITY.md)
- [Prior work and originality](RESEARCH_NOVELTY_VERIFICATION.md)
- [Methodology decision](FINAL_METHODOLOGY_DECISION.md)
- [Reserved-test protocol](RESERVED_TEST_EVALUATION_PROTOCOL.md)
- [Executive handoff](EXECUTIVE_SUMMARY_FOR_CHATGPT.md)
