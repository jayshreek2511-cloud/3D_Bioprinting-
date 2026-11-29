# Pattern-specific geometry

F01 categorical, F02 width, F03 infill coverage, F04 combined width/coverage, F05 specialist classifiers, F06 specialist classifiers plus geometry, F07 shared classifier and pattern-specific auxiliary heads. Three paired optimizer seeds use identical images, draws and updates. F05 and F06 consume known printing pattern at inference. F07 needs pattern during training only. Pattern labels come from the official folders and authored simulator; real deployment would need verified print-program availability or a validated pattern predictor.

| Arm | New real F1 ± SD | New path F1 | Palette F1 | Zoom F1 | False acceptance | False rejection | Auxiliary exposures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F01 | 0.740 ± 0.034 | 0.732 | 0.539 | 0.707 | 0.162 | 0.413 | 0.000 |
| F02 | 0.744 ± 0.025 | 0.765 | 0.621 | 0.668 | 0.237 | 0.283 | 1200.000 |
| F03 | 0.754 ± 0.018 | 0.724 | 0.564 | 0.698 | 0.235 | 0.260 | 1200.000 |
| F04 | 0.757 ± 0.019 | 0.734 | 0.610 | 0.707 | 0.238 | 0.247 | 2400.000 |
| F05 | 0.757 ± 0.033 | 0.725 | 0.526 | 0.696 | 0.174 | 0.350 | 0.000 |
| F06 | 0.750 ± 0.021 | 0.766 | 0.579 | 0.737 | 0.185 | 0.347 | 2400.000 |
| F07 | 0.744 ± 0.017 | 0.735 | 0.638 | 0.762 | 0.160 | 0.408 | 2400.000 |
| Arm | Real line F1 | Real infill F1 |
| --- | --- | --- |
| F01 | 0.794 | 0.683 |
| F02 | 0.789 | 0.697 |
| F03 | 0.788 | 0.720 |
| F04 | 0.811 | 0.702 |
| F05 | 0.817 | 0.694 |
| F06 | 0.812 | 0.687 |
| F07 | 0.802 | 0.683 |

The only infill target is projected local coverage. It does not carry pass age and can be nonmonotone in emitter scale. Width eligibility follows the independent line checks. The three seed differences and corresponding error tradeoffs are descriptive. Added experimental heads remain exploratory.
