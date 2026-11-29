# Final methodology decision

**Retain Swin as the strongest validation-selected full-data standalone reference. CACT did not clear the primary gate.** These are candidate-selection data on the previously exposed cohort. The reserved test was not opened.

1. **Full natural-mixture training.** Full-cycle minus balanced 100K endpoint macro F1 changes were R18 +1.65 pp, Mobile +1.96 pp, Swin +1.70 pp. The comparison changes source composition, count and total presentations. Use the 1,440→2,880→7,512 within-roster curve to interpret convergence.
2. **Real-only training.** For Mobile at 50000 images, real minus mixed was +0.54 pp overall and +0.61 pp on infill. For Mobile at 100000 images, real minus mixed was +0.86 pp overall and +1.37 pp on infill. For Swin at 50000 images, real minus mixed was +0.54 pp overall and +0.77 pp on infill. For Swin at 100000 images, real minus mixed was +1.05 pp overall and +1.59 pp on infill. Effects are conditional on the chosen count, arm and compatible class/pattern mixture.
3. **Swin at full scale.** Full-cycle mean overall/infill F1 was 0.988/0.981 for Swin, 0.986/0.978 for Mobile and 0.974/0.964 for R18.
4. **Routing versus random.** At the primary achieved rate, ordinary entropy changed overall F1 by +1.00 pp versus the median of 100 matched-count random routes. It corrected 32 errors and introduced 7. Oracle separation remains a theoretical accuracy bound.
5. **Performance margins.** The prespecified operating policy did not pass all exposed-development gates. Primary overall and infill changes were -0.05 and +0.00 pp, with lower one-sided bounds -0.15 and +0.00 pp.
6. **Measured latency.** The balanced panel mean was 5.24 ms for the cascade and 12.21 ms for standalone Swin. The table below includes both faster-model references, with full timing detail in the measured report.
7. **Referral workload.** The 80% coverage-target setting referred 411 cases and reduced the nominal accepted-defect count from 17 to 5. It shifts work to inspection, and physical safety remains unverified.
8. **Reserved-test readiness.** Do not advance this cascade to the reserved test on the strength of these data. Preserve the candidate results and the standalone reference.

| Timing panel | Policy | Mean ms | P95 ms |
| --- | --- | --- | --- |
| balanced | R18 | 3.321 | 3.758 |
| balanced | Mobile | 7.718 | 8.579 |
| balanced | Swin | 12.207 | 13.288 |
| balanced | R18/entropy/20/replace | 5.237 | 14.955 |
| natural_proxy | R18 | 3.278 | 3.673 |
| natural_proxy | Mobile | 7.720 | 8.482 |
| natural_proxy | Swin | 12.223 | 13.474 |
| natural_proxy | R18/entropy/20/replace | 7.108 | 15.274 |

No new architecture search or operating deployment was initiated.
