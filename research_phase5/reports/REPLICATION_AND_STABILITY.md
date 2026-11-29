# Replication and statistical stability

Seeds 42–44 replay exactly, including the original real score and sampler SHA-256. Five new paired seeds (45–49) use the same Phase 4 selected image IDs, batch draws, initial backbone and classification head, ImageNet normalization, Adam schedule, 150 updates and held-trajectory checkpoint selection. The training trace stores all 32 image IDs for each update. Arm initial-state and draw hashes match within each seed. Each run processes 4,800 classification views. The replay writes only under Phase 5.

| Seed block | Cohort | Categorical mean ± SD | Width mean ± SD | Paired difference [95% t interval] |
| --- | --- | --- | --- | --- |
| old | real | 0.706 ± 0.058 | 0.741 ± 0.016 | +0.034 [-0.081, +0.149], 2/3 positive |
| old | real_dhash_excluded | 0.701 ± 0.060 | 0.736 ± 0.023 | +0.035 [-0.077, +0.147], 2/3 positive |
| old | real_line | 0.719 ± 0.092 | 0.775 ± 0.023 | +0.057 [-0.124, +0.237], 2/3 positive |
| old | real_infill | 0.692 ± 0.035 | 0.705 ± 0.015 | +0.013 [-0.046, +0.073], 2/3 positive |
| old | trajectory_base | 0.800 ± 0.010 | 0.873 ± 0.040 | +0.073 [-0.045, +0.192], 3/3 positive |
| old | palette_held_palette | 0.648 ± 0.163 | 0.477 ± 0.083 | -0.172 [-0.783, +0.440], 1/3 positive |
| new | real | 0.726 ± 0.023 | 0.726 ± 0.039 | +0.000 [-0.069, +0.070], 2/5 positive |
| new | real_dhash_excluded | 0.724 ± 0.024 | 0.721 ± 0.039 | -0.004 [-0.078, +0.071], 2/5 positive |
| new | real_line | 0.749 ± 0.023 | 0.755 ± 0.048 | +0.006 [-0.067, +0.079], 2/5 positive |
| new | real_infill | 0.699 ± 0.034 | 0.695 ± 0.035 | -0.004 [-0.082, +0.074], 2/5 positive |
| new | trajectory_base | 0.753 ± 0.058 | 0.769 ± 0.069 | +0.016 [-0.009, +0.041], 4/5 positive |
| new | palette_held_palette | 0.612 ± 0.183 | 0.483 ± 0.217 | -0.128 [-0.382, +0.125], 1/5 positive |

The near-duplicate sensitivity uses the frozen radius ≤3 dHash screen from Phase 3 on the same real development cohort. It is a fixed-checkpoint subset check. File hashes do not prove independence of different frames. Intervals are paired training-seed intervals conditional on a fixed image cohort.

Across the five new seeds, the width-minus-baseline mean real shift was +0.000. The leave-one-seed-out means were -0.020, +0.009, -0.009, +0.011, +0.010. Baseline F1 and paired lift had a descriptive correlation of -0.830. Change scores share the baseline algebraically, so this statistic cannot identify a causal seed effect. The former lift was sensitive to a weak categorical seed, and the new seed block did not reproduce a stable advantage.

New-seed mean shifts were -0.077 defective→Good, +0.011 Good→Over and +0.107 Good→Under. Held trajectory width MAE was 4.548 ± 1.498 grid pixels. Per-class precision and recall, logits, confusion counts and exact exposure histories are retained per seed. [Figure](../figures/replication_learning_curves.png)
