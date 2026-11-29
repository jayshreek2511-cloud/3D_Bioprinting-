# Final methodology candidates

**Swin did not clear the large-budget development advancement gate.** The largest completed balanced budget was 100,000 images. The strongest CNN was Mobile. Swin minus that CNN was +0.63 [-0.56, +1.81] points overall and +1.26 [-1.23, +3.75] points in infill. Swin's defective-to-Good rate changed by +0.25 points. These are comparisons on previously exposed release-train images.

| Balanced budget | Strongest CNN | Swin overall pp | Swin infill pp |
| --- | --- | --- | --- |
| 4000 | Mobile | +1.23 | +1.33 |
| 10000 | Mobile | +0.75 | +1.66 |
| 25000 | Mobile | +0.32 | +0.22 |
| 50000 | Mobile | +0.22 | +0.38 |
| 100000 | Mobile | +0.63 | +1.26 |

**Accuracy-first candidate.** Keep Swin conditional on those fit budgets and sensitivity analyses that show a practical benefit. Keep the strongest standalone CNN at each budget as the comparison reference.

**Latency-first candidate.** ResNet18 has the lowest measured standalone mean latency in the archived-checkpoint panel. MobileNetV3 remains a separate accuracy and compute comparison.

**Adaptive candidate.** R18_entropy_20 is the fastest cascade passing the descriptive tolerance screen. It reached 0.916 overall F1 at 6.39 ms mean and 15.01 ms P95, compared with 0.917, 13.09 ms and 22.47 ms for standalone Swin. Its threshold is a candidate for later controlled evaluation. The policy analysis uses archived 2K checkpoints and cannot establish identical gains for a larger trained model or independent runs.

All five balanced budgets were completed. The full eligible natural-composition roster is materialized. The full natural-mixture fits were deferred to a separate disk-backed run because this stage changes the source and class composition. 25,000: Mobile was the validation comparator, Swin delta +0.53 pp, gate closed. 50,000: Mobile was the validation comparator, Swin delta +0.39 pp, gate closed. Follow the exact resume commands for a future separately reported study. The official test was reserved. No publication methodology or external deployment was finalized.
