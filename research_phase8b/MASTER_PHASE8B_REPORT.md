# Master Phase 8B report

**Do not advance a Transformer architecture on the current evidence.** Among the six primary arms, R18 led on both overall and infill macro F1.

| Primary arm | Overall real macro F1 | Real line | Real infill |
| --- | --- | --- | --- |
| M01 | 0.808 | 0.847 | 0.769 |
| M02 | 0.820 | 0.857 | 0.782 |
| M03 | 0.824 | 0.869 | 0.779 |
| M04 | 0.822 | 0.858 | 0.787 |
| M05 | 0.799 | 0.810 | 0.788 |
| R18 | 0.854 | 0.898 | 0.811 |

The 4 × 4 and 14 × 14 comparisons originate from one pretrained ResNet18 Layer3 map. Fine vs coarse attention changed overall macro F1 by +0.41 points and infill macro F1 by -0.34 points. Fine vs coarse static changed overall macro F1 by -2.28 points and infill macro F1 by +0.15 points. Fine attention vs static changed overall macro F1 by +2.44 points and infill macro F1 by -0.96 points. Coarse attention vs static changed overall macro F1 by -0.25 points and infill macro F1 by -0.47 points. Held evaluation was opened once checkpoints, paired draws, endpoints, thresholds, estimators and inputs were fingerprinted. The historical official test was untouched.

The study completed 90 fits, including the six primary models, three subset draws across four efficiency budgets for the validation-selected trio, and the validation-gated fusion comparison. No new physical print or human annotation results were generated. Independent real printing runs are unverified.

[Frozen protocol](FROZEN_EXPERIMENT_PROTOCOL.md) · [Progress and deferred work](PHASE8B_PROGRESS.md)

- [Implementation](MODEL_IMPLEMENTATION_AUDIT.md)
- [Spatial resolution](SPATIAL_RESOLUTION_RESULTS.md)
- [Attention specificity](ATTENTION_SPECIFICITY_RESULTS.md)
- [Patterns](PATTERN_SPECIFIC_RESULTS.md)
- [Data efficiency](DATA_EFFICIENCY_RESULTS.md)
- [Fusion](MULTISCALE_DECISION.md)
- [Held simulation](SIMULATION_ROBUSTNESS.md)
- [Reliability](RELIABILITY_RESULTS.md)
- [Leakage sensitivity](LEAKAGE_SENSITIVITY.md)
- [Compute](COMPUTATIONAL_COST.md)
- [Significance](RESEARCH_SIGNIFICANCE.md)
- [Decision](METHODOLOGY_DECISION.md)
- [Executive summary](EXECUTIVE_SUMMARY_FOR_CHATGPT.md)
