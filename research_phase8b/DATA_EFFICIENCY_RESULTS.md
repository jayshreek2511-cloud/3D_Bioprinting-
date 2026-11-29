# Data efficiency

Validation selected M02, with M04 as the same-grid static comparator. The new full CNN R18 was run on the identical memberships and draws. Each nested count used three disjoint subset masters and two paired optimizer seeds, reusing the six compatible primary fits. Real and official synthetic were split equally throughout. The update budget remained 360 × 64 presentations. Thus the smallest pool is repeated most often. The comparison is efficiency in unique task-fit images at fixed exposures. External ImageNet pretraining and the validation and calibration rosters are excluded from the task-fit count and must be disclosed alongside it.

| Fit count | Real | Synthetic | Arm | Overall F1 | Line F1 | Infill F1 | Infill between-subset SD | Mean within-subset infill SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 500 | 250 | 250 | M02 | 0.793 | 0.843 | 0.743 | 0.016 | 0.008 |
| 500 | 250 | 250 | M04 | 0.791 | 0.857 | 0.725 | 0.013 | 0.014 |
| 500 | 250 | 250 | R18 | 0.807 | 0.863 | 0.748 | 0.026 | 0.014 |
| 1000 | 500 | 500 | M02 | 0.822 | 0.869 | 0.774 | 0.010 | 0.021 |
| 1000 | 500 | 500 | M04 | 0.802 | 0.855 | 0.749 | 0.008 | 0.041 |
| 1000 | 500 | 500 | R18 | 0.843 | 0.893 | 0.793 | 0.010 | 0.019 |
| 2000 | 1000 | 1000 | M02 | 0.814 | 0.860 | 0.768 | 0.025 | 0.025 |
| 2000 | 1000 | 1000 | M04 | 0.831 | 0.875 | 0.787 | 0.011 | 0.017 |
| 2000 | 1000 | 1000 | R18 | 0.861 | 0.903 | 0.818 | 0.006 | 0.005 |
| 4000 | 2000 | 2000 | M02 | 0.843 | 0.866 | 0.821 | 0.005 | 0.033 |
| 4000 | 2000 | 2000 | M04 | 0.836 | 0.878 | 0.793 | 0.057 | 0.012 |
| 4000 | 2000 | 2000 | R18 | 0.879 | 0.918 | 0.840 | 0.011 | 0.007 |

| Fit count | M02 minus | Subset 82001 pp | Subset 82002 pp | Subset 82003 pp | Mean infill pp |
| --- | --- | --- | --- | --- | --- |
| 500 | M04 | +1.59 | +1.83 | +2.13 | +1.85 |
| 500 | R18 | -2.46 | +2.44 | -1.51 | -0.51 |
| 1000 | M04 | +2.64 | +2.38 | +2.68 | +2.57 |
| 1000 | R18 | -2.77 | -1.81 | -1.00 | -1.86 |
| 2000 | M04 | -1.44 | -3.88 | -0.46 | -1.92 |
| 2000 | R18 | -4.75 | -7.36 | -2.93 | -5.01 |
| 4000 | M04 | -1.80 | +9.16 | +0.74 | +2.70 |
| 4000 | R18 | -0.83 | -1.20 | -3.73 | -1.92 |

| M02 at 2,000 minus control at 4,000 | Infill subset effects pp | Mean infill pp |
| --- | --- | --- |
| M04 | -7.81, +1.41, -1.21 | -2.54 |
| R18 | -6.85, -8.95, -5.68 | -7.16 |

The two-adjacent-budget criterion requiring positive infill effects across all three draws was met against M04, and unmet against R18. R18 had the highest mean infill F1 at all four measured budgets. The 2,000-versus-4,000 differences are a practical margin check. They do not establish equivalence from three draws and two optimizer replicates. The curves reflect this balanced real-plus-official-synthetic mixture.

[Learning curves with subset-mean SD](figures/learning_curves.png) · [Full efficiency and per-run results](results/statistics.json)
