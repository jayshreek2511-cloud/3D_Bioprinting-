# Methodology decision

**Do not advance a Transformer architecture on the current evidence.** Among the six primary arms, R18 led on both overall and infill macro F1. The conventional full pretrained R18 remains the external comparison reference. M02 was selected for diagnostic comparison by validation only, and this label did not authorize adoption.

Relative to R18, M02 changed mean infill F1 by -2.88 points, line F1 by -4.12 points, and nominal defective→Good rate by +6.33 points. Against the same-grid mixer the mean infill effect was -0.47 points. The adoption criteria require practical improvement against both controls, seed and subset reproducibility, limited line and directed-error harm, and stability to predeclared filtering. Computation, calibration and simulated sensitivities inform adoption but do not change the controlled significance test.

Neither the earlier pooled MLP nor the fact that one attention head performed well in a subgroup supplies evidence of a general architectural advantage. The comparison supports reporting resolution and mixing effects as originally defined, with negative results and intervals. Retain the reference and keep independent printing-run claims open. The reserved test was not accessed.
