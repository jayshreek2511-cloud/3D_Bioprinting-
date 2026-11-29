# Real and official synthetic efficiency

R18 and Swin use 720 updates on two file-disjoint subset masters and two paired seeds each. Class and pattern are balanced per source. The 3K source pools are nested in their 6K counterparts.

| Model | Arm | Real | Synthetic | Overall F1 | Line F1 | Infill F1 | Infill by subset draw |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R18 | real3 | 3000 | 0 | 0.925 | 0.962 | 0.887 | 0.881, 0.894 |
| R18 | real6 | 6000 | 0 | 0.939 | 0.969 | 0.909 | 0.903, 0.914 |
| R18 | mixed6 | 3000 | 3000 | 0.908 | 0.953 | 0.862 | 0.862, 0.863 |
| R18 | syn9 | 3000 | 6000 | 0.898 | 0.938 | 0.859 | 0.868, 0.850 |
| R18 | real9 | 6000 | 3000 | 0.926 | 0.965 | 0.887 | 0.887, 0.886 |
| Swin | real3 | 3000 | 0 | 0.940 | 0.976 | 0.903 | 0.897, 0.908 |
| Swin | real6 | 6000 | 0 | 0.951 | 0.978 | 0.925 | 0.920, 0.929 |
| Swin | mixed6 | 3000 | 3000 | 0.929 | 0.967 | 0.890 | 0.884, 0.896 |
| Swin | syn9 | 3000 | 6000 | 0.935 | 0.970 | 0.899 | 0.893, 0.905 |
| Swin | real9 | 6000 | 3000 | 0.952 | 0.982 | 0.922 | 0.923, 0.920 |

| Model | Contrast | Overall mean pp | Infill draw 1 pp | Infill draw 2 pp | Infill mean pp |
| --- | --- | --- | --- | --- | --- |
| R18 | equal_total_mixed6_vs_real6 | -3.06 | -4.16 | -5.07 | -4.61 |
| R18 | add_synthetic_0_to_3k_fixed_real3 | -1.68 | -1.88 | -3.08 | -2.48 |
| R18 | add_synthetic_3k_to_6k_fixed_real3 | -0.95 | +0.63 | -1.30 | -0.33 |
| R18 | double_real_fixed_synthetic0 | +1.38 | +2.28 | +1.99 | +2.14 |
| R18 | double_real_fixed_synthetic3 | +1.80 | +2.53 | +2.29 | +2.41 |
| Swin | equal_total_mixed6_vs_real6 | -2.29 | -3.63 | -3.27 | -3.45 |
| Swin | add_synthetic_0_to_3k_fixed_real3 | -1.11 | -1.30 | -1.22 | -1.26 |
| Swin | add_synthetic_3k_to_6k_fixed_real3 | +0.60 | +0.87 | +0.88 | +0.88 |
| Swin | double_real_fixed_synthetic0 | +1.18 | +2.33 | +2.05 | +2.19 |
| Swin | double_real_fixed_synthetic3 | +2.34 | +3.91 | +2.41 | +3.16 |

The equal-total comparison substitutes 3K official synthetic for 3K real. The other rows vary one source while holding the other fixed. Source-specific exposure counts differ with the mixture because total updates match. These are descriptive comparisons of within-release source counts.

Swin with 3K real plus 3K synthetic differed from R18 with 6K real only by **-1.83 points** on infill F1. Swin with 3K real only differed by **-0.57 points**. These point estimates do not establish a real-label equivalence margin or reduced independent acquisition needs.
