# Master Phase 9 report

**Swin did not clear the large-budget development advancement gate.** R18_entropy_20 is the fastest cascade passing the descriptive tolerance screen. It reached 0.916 overall F1 at 6.39 ms mean and 15.01 ms P95, compared with 0.917, 13.09 ms and 22.47 ms for standalone Swin.

| Balanced training budget | Overall macro F1 R18 | Mobile | Swin | Infill R18 | Mobile | Swin |
| --- | --- | --- | --- | --- | --- | --- |
| 4000 | 0.910 | 0.923 | 0.936 | 0.875 | 0.880 | 0.894 |
| 10000 | 0.928 | 0.943 | 0.951 | 0.896 | 0.905 | 0.922 |
| 25000 | 0.939 | 0.956 | 0.959 | 0.901 | 0.931 | 0.933 |
| 50000 | 0.951 | 0.965 | 0.967 | 0.918 | 0.940 | 0.944 |
| 100000 | 0.957 | 0.964 | 0.970 | 0.935 | 0.938 | 0.950 |

The 480,725 eligible files come from the verified archived train census. Phase 9 completed 85 fit records including compatible historical 4K runs and source contrasts. The protected evaluation is the 2,000 real images already opened in Phase 8C, with separate validation and calibration. Keep the official test reserved. Run or augmentation-parent independence remains unknown.

All five balanced budgets were completed. The full eligible natural-composition roster is materialized. The full natural-mixture fits were deferred to a separate disk-backed run because this stage changes the source and class composition.



[Frozen protocol](FROZEN_PROTOCOL.md) · [Progress and deferred experiments](PHASE9_PROGRESS.md)

- [Eligibility](FULL_DATASET_ELIGIBILITY_AUDIT.md)
- [Compute feasibility](COMPUTE_FEASIBILITY_REPORT.md)
- [Scaling](ARCHITECTURE_SCALING_RESULTS.md)
- [Source efficiency](REAL_SYNTHETIC_DATA_EFFICIENCY.md)
- [Convergence and cost](CONVERGENCE_AND_COMPUTATIONAL_COST.md)
- [Routing](ADAPTIVE_INFERENCE_RESULTS.md)
- [Measured Pareto trade-off](ACCURACY_LATENCY_PARETO_ANALYSIS.md)
- [Reliability](RELIABILITY_AND_CALIBRATION.md)
- [Simulation robustness](ROBUSTNESS_RESULTS.md)
- [Research significance](RESEARCH_NOVELTY_ASSESSMENT.md)
- [Candidates](FINAL_METHODOLOGY_CANDIDATES.md)
- [Executive handoff](EXECUTIVE_SUMMARY_FOR_CHATGPT.md)
