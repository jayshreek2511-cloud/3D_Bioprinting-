# Pattern-specific Transformer results

The Phase 3 CSVs supply image IDs and hard predictions. Phase 4 supplied H01–H03 checkpoints and aggregate scores. Phase 8A reconstructed H per-image decisions with archived checkpoints for the same 1,200 official development IDs. All 36 verification checks matched archived confusion matrices across four cohorts and nine checkpoints. No images from the reserved test were evaluated. The authored simulation rows retain their original separate cohorts and are not pooled into real estimates.

The following are candidate-minus-control differences in percentage points. F1 increases and directed error decreases are favorable. Real line and infill each contain 300 images. Intervals are descriptive t intervals over three paired training seeds. They do not estimate run-level uncertainty or adjust for retrospective subgroup comparisons.

## H02 versus H01 global pooling

| Cohort | Metric | Seed 42 | Seed 43 | Seed 44 | Mean [95% seed interval] |
| --- | --- | --- | --- | --- | --- |
| real | macro_f1 | +1.15 | -0.14 | -0.45 | +0.19 [-1.92, +2.30] |
| real | good_to_over | +1.50 | -2.00 | -3.50 | -1.33 [-7.71, +5.04] |
| real | defective_to_good | -1.50 | +1.00 | +2.00 | +0.50 [-3.98, +4.98] |
| real_line | macro_f1 | -0.06 | -1.63 | -2.33 | -1.34 [-4.22, +1.54] |
| real_line | good_to_over | +2.00 | +1.00 | +1.00 | +1.33 [-0.10, +2.77] |
| real_line | defective_to_good | -2.00 | +2.00 | +2.50 | +0.83 [-5.29, +6.96] |
| real_infill | macro_f1 | +2.41 | +1.35 | +1.46 | +1.74 [+0.29, +3.20] |
| real_infill | good_to_over | +1.00 | -5.00 | -8.00 | -4.00 [-15.38, +7.38] |
| real_infill | defective_to_good | -1.00 | +0.00 | +1.50 | +0.17 [-2.96, +3.29] |

## H02 versus H03 pooled residual MLP

| Cohort | Metric | Seed 42 | Seed 43 | Seed 44 | Mean [95% seed interval] |
| --- | --- | --- | --- | --- | --- |
| real | macro_f1 | -0.12 | +0.01 | +1.59 | +0.49 [-1.87, +2.85] |
| real | good_to_over | +6.00 | +3.00 | -4.50 | +1.50 [-11.94, +14.94] |
| real | defective_to_good | +0.75 | +0.00 | +0.50 | +0.42 [-0.53, +1.37] |
| real_line | macro_f1 | -0.73 | -0.63 | +0.72 | -0.21 [-2.22, +1.79] |
| real_line | good_to_over | +5.00 | -2.00 | -4.00 | -0.33 [-12.07, +11.41] |
| real_line | defective_to_good | -2.00 | +2.50 | +1.00 | +0.50 [-5.19, +6.19] |
| real_infill | macro_f1 | +0.60 | +0.58 | +2.48 | +1.22 [-1.50, +3.93] |
| real_infill | good_to_over | +7.00 | +8.00 | -5.00 | +3.33 [-14.64, +21.30] |
| real_infill | defective_to_good | +3.50 | -2.50 | +0.00 | +0.33 [-7.15, +7.82] |

## Real per-class F1

| Arm | Cohort | Good | Under | Over |
| --- | --- | --- | --- | --- |
| B01 | real | 0.644 | 0.858 | 0.766 |
| B01 | real_line | 0.647 | 0.843 | 0.753 |
| B01 | real_infill | 0.639 | 0.873 | 0.777 |
| B02 | real | 0.870 | 0.955 | 0.919 |
| B02 | real_line | 0.936 | 0.973 | 0.965 |
| B02 | real_infill | 0.805 | 0.937 | 0.874 |
| B03 | real | 0.769 | 0.909 | 0.860 |
| B03 | real_line | 0.849 | 0.928 | 0.922 |
| B03 | real_infill | 0.685 | 0.890 | 0.802 |
| B04 | real | 0.643 | 0.866 | 0.782 |
| B04 | real_line | 0.639 | 0.832 | 0.763 |
| B04 | real_infill | 0.648 | 0.898 | 0.796 |
| H01 | real | 0.865 | 0.953 | 0.915 |
| H01 | real_line | 0.938 | 0.973 | 0.966 |
| H01 | real_infill | 0.790 | 0.933 | 0.866 |
| H02 | real | 0.869 | 0.956 | 0.913 |
| H02 | real_line | 0.917 | 0.970 | 0.949 |
| H02 | real_infill | 0.821 | 0.943 | 0.877 |
| H03 | real | 0.862 | 0.941 | 0.920 |
| H03 | real_line | 0.922 | 0.966 | 0.955 |
| H03 | real_infill | 0.801 | 0.918 | 0.885 |

The strongest overlooked signal is directional consistency of H02 on real infill, positive in all three seeds against both controls. The descriptive interval clears zero against pooling and spans zero against H03. For real lines, H02 trails pooling in all three seeds. Overall gains are small and coexist with a higher mean defective-to-Good rate. The matched MLP is a pooled control and cannot identify attention as the cause of the infill signal. The real cohort supplied H checkpoint selection, and this subgroup review is retrospective. The result motivates a preregistered infill hypothesis rather than a subgroup superiority claim.

[Paired seed-level CSV, including all class F1 and Phase 3 contrasts](results/paired_deltas.csv) · [Replay verification](results/replay_checks.csv)
