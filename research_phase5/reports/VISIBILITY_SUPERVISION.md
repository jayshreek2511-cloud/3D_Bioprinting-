# Visibility-aware supervision

G01 categorical, G02 projected mask, G03 optical Cryptomatte, G04 geometry-shuffled projected mask and G05 width were compared on identical image draws. G02/G03/G04 share the same 10 base-view fit states with matched projected and validated optical masks. G05 uses the width-eligible subset of that optical set. This restriction preserves valid line measurements while reducing available targets. Mask objectives use equal BCE and soft Dice at 0.1 auxiliary weight. The shuffled targets permute training geometry IDs. No real mask enters training.

The new held simulation adds 19 validated optical targets without increasing fit-label count. The independent optical check compares each trained mask head with both targets on those same held base frames.

| Arm | New real F1 | New path F1 | New projected IoU | New optical IoU | Predicted foreground |
| --- | --- | --- | --- | --- | --- |
| G01 | 0.740 | 0.732 | — | — | — |
| G02 | 0.757 | 0.700 | 0.407 | 0.406 | 0.131 |
| G03 | 0.731 | 0.726 | 0.314 | 0.313 | 0.107 |
| G04 | 0.755 | 0.785 | 0.055 | 0.055 | 0.020 |
| G05 | 0.752 | 0.806 | — | — | — |

Sparse masks and low IoU limit mechanistic claims. Classification changes do not demonstrate optical segmentation as the cause. These are simulated labels and comparisons. Real segmentation accuracy remains unmeasured.
