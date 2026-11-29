# Ordinal and pattern-conditioned learning

Each task used three seeds, 150 updates, the same mixed-source pool and full pretrained ResNet18. G01 is categorical, G02 uses cumulative ordinal probabilities, G03 adds an ordinal auxiliary, G03steady limits the auxiliary to labeled synthetic steady states, G04 adds a pattern embedding, G05 uses pattern-specific classifiers, and G06 uses pattern-specific width and coverage targets. G03 uses nominal categories for the ordinal auxiliary on all sources. In G03steady, real samples keep categorical supervision because trajectory phase is unknown. Pattern was provided by the official folder labels or authored simulation configuration. Deployment needs a known print program or a separately validated pattern predictor.

| Arm | Real F1 | Real line | Real infill | Held trajectory | Held steady | Held post-step | Held line | Held infill | Good→Over | Defective→Good |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G01 | 0.706 | 0.719 | 0.692 | 0.800 | 0.780 | 0.644 | 0.777 | 0.821 | 0.207 | 0.252 |
| G02 | 0.719 | 0.714 | 0.720 | 0.785 | 0.770 | 0.622 | 0.802 | 0.755 | 0.222 | 0.236 |
| G03 | 0.720 | 0.740 | 0.695 | 0.868 | 0.827 | 0.667 | 0.867 | 0.850 | 0.197 | 0.275 |
| G03steady | 0.713 | 0.739 | 0.686 | 0.798 | 0.822 | 0.583 | 0.765 | 0.812 | 0.332 | 0.154 |
| G04 | 0.698 | 0.726 | 0.669 | 0.889 | 0.897 | 0.613 | 0.859 | 0.917 | 0.180 | 0.293 |
| G05 | 0.734 | 0.752 | 0.715 | 0.759 | 0.747 | 0.625 | 0.827 | 0.682 | 0.322 | 0.149 |
| G06 | 0.711 | 0.712 | 0.707 | 0.819 | 0.833 | 0.611 | 0.848 | 0.790 | 0.218 | 0.232 |

Ordinal labels correspond to nominal extrusion amount. Compared with categorical at matched seeds, G02 changed trajectory steady macro F1 by -0.010 and post-step F1 by -0.022. Steady and transition slices have different sample sizes, and the post-step subset lacks a Good transition in the held trajectories. Macro F1 uses the same three-label convention in every slice, assigning zero to an unsupported class. Compare within slices and inspect confusion/support in the raw JSON. None of the ordinal objectives represents severity.
