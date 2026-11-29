# Noninferiority analysis

**The prespecified operating policy did not pass all exposed-development gates.** The sole primary policy was full-data seed-51 R18 entropy at the 20% target with probability replacement, designated before opening Phase 10 results. The standalone classification comparator **Swin** was chosen by the frozen validation rule. Standalone Swin is the latency comparator. A different post hoc route, fusion, threshold or pretrained architecture cannot substitute for this result.

| Endpoint | Point estimate | One-sided bound | Bound | Practical limit | Pass |
| --- | --- | --- | --- | --- | --- |
| overall | -0.05 | lower95 | -0.15 | -0.50 | True |
| infill | +0.00 | lower95 | +0.00 | -0.50 | True |
| defect_accept | +0.08 | upper95 | +0.23 | +1.00 | True |
| balanced mean ratio | 0.429 | upper95 | 0.482 | 0.800 | True |
| balanced p95 ratio | 1.125 | upper95 | 1.163 | 1.100 | False |
| natural_proxy mean ratio | 0.582 | upper95 | 0.648 | 0.800 | True |
| natural_proxy p95 ratio | 1.134 | upper95 | 1.165 | 1.100 | False |

Classification effects and limits are in percentage points. Latency rows are cascade/standalone ratios. Accuracy bounds use 2,000 paired stratified image resamples. Latency bounds use 2,000 paired image resamples with all three timing repetitions retained. The overall and infill lower bounds must satisfy −0.50 pp, the additional defective-to-Good upper bound +1.00 pp, the mean latency ratio upper bound 0.80 and P95 upper bound 1.10 on both panels. These prespecified engineering tolerances have no physical or clinical validation.

The joint claim needs every one-sided test to pass. This intersection–union procedure applies to one primary policy with a conjunction of endpoints. Secondary policy results and hash sensitivities are descriptive. Data are already exposed and run-level independence is unknown. Bounds condition on the checkpoints and this released cohort. A point estimate alone does not establish noninferiority.
