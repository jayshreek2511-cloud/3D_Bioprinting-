# Counterfactual objective failure analysis

The Phase 3 small-CNN collapse reproduced across three seeds at 96 updates. In a separate seed-42 extension, 288 updates recovered held-base macro F1 (0.787 controlled only and 0.812 original paired loss). Real transfer remained weak (0.218 and 0.231). Short optimization explains part of the original failure.

The pretrained screen fixes 150 updates, the paired geometry pool, RNG-generated draws, and two views per state. Each update has 16 states, 6 Good, 5 Under and 5 Over, with 32 total views. All methods use RGB ImageNet normalization. F01 repeats base views; F02 flips and scales the second normalized view; F03 uses verified recolors; F04 constrains the full embedding; F05 constrains a dedicated projection; F06 adds projected-area regression; F07 uses verified within-batch area differences for a margin; F08 adds a variance floor and area regression. F07 negatives require distinct mesh IDs and an observed area difference exceeding 3% of the projected grid, independent of emitter-scale ordering. The weight sweep varies only F05, alongside the original 0.75 full-embedding reference.

| Arm | Weight | Seeds | Held trajectory F1 | Held palette F1 | Real F1 | Appearance distance | Geometry distance | Effective rank | Width-probe MAE px |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F01 | 0.1 | 3 | 0.823 | 0.324 | 0.320 | 0.461 | 0.544 | 24.2 | 1.750 |
| F02 | 0.1 | 3 | 0.831 | 0.552 | 0.389 | 0.355 | 0.535 | 23.5 | 2.047 |
| F03 | 0.1 | 3 | 0.799 | 0.255 | 0.369 | 0.350 | 0.456 | 25.2 | 1.587 |
| F04 | 0.1 | 3 | 0.804 | 0.208 | 0.381 | 0.085 | 0.482 | 22.9 | 1.511 |
| F04 | 0.75 | 3 | 0.767 | 0.205 | 0.375 | 0.031 | 0.370 | 20.9 | 1.616 |
| F05 | 0.01 | 1 | 0.803 | 0.205 | 0.395 | 0.322 | 0.478 | 27.4 | 1.976 |
| F05 | 0.05 | 1 | 0.869 | 0.205 | 0.359 | 0.374 | 0.544 | 23.5 | 2.085 |
| F05 | 0.1 | 3 | 0.789 | 0.205 | 0.360 | 0.324 | 0.484 | 27.5 | 1.383 |
| F05 | 0.25 | 3 | 0.833 | 0.205 | 0.420 | 0.326 | 0.460 | 27.1 | 1.710 |
| F06 | 0.1 | 3 | 0.776 | 0.205 | 0.376 | 0.270 | 0.457 | 26.2 | 1.737 |
| F07 | 0.1 | 3 | 0.826 | 0.205 | 0.387 | 0.274 | 0.486 | 26.5 | 1.563 |
| F08 | 0.1 | 3 | 0.729 | 0.208 | 0.381 | 0.318 | 0.419 | 27.9 | 1.827 |

Distances are backbone cosine distances. Appearance distances use identical-geometry base/color pairs on held trajectories. Geometry distances compare the largest projected-area separation within the same pattern. Area supervision is in normalized grid units. Width MAE is a held linear probe fit on the training embeddings, not a width head error. Per-dimension standard deviations and class-center separation ratios are stored in each result. Gradient snapshots record weighted shared-layer norms at steps 1, 75 and 150. Reduced appearance distance can coexist with reduced area separation, lower signal variance, or worse errors on another cohort.

F07 versus F01 changed held-trajectory F1 by +0.003 and provisional real F1 by +0.067. The evidence is conditional on these trajectories, seeds and short fine-tuning. Use the actual paired seed deltas and the rank/variance diagnostics to assess collapse. Neither an improvement in palette accuracy nor small pair distances establishes a general-purpose geometry-preserving representation.

The exploratory 0.25 projection weight had promising seed-42 real F1 and was repeated at seeds 43 and 44. The mean was 0.420 real, 0.833 held trajectory and 0.205 held palette. In its trained projection head, mean appearance and different-geometry distances were 0.002 and 0.006. The table's backbone metrics are separate. The held-palette limitation remained after replication.

