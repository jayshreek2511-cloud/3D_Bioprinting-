# Shortcut diagnostics

All treatments used the same lightweight CNN, seed 42, update budget, evaluation IDs and development selection rule. D07 changes the fit sampling distribution with replacement while retaining the fixed eligible training pool and 6,000 draws per epoch.

| View or sampling condition | Overall macro F1 | Real development macro F1 |
|---|---:|---:|
| D01 RGB | 0.646 | 0.709 |
| D02 grayscale | 0.595 | 0.648 |
| D03 Canny edges | 0.501 | 0.592 |
| D04 detector-centered 88 px crop resized to 128 | 0.638 | 0.649 |
| D05 fixed central disk replaced by neutral gray | 0.428 | 0.442 |
| D06 low-saturation corner patches on neutral canvas | 0.362 | 0.402 |
| D07 corpus-prior weighted RGB sampling | 0.502 | 0.423 |

The Hough candidate rule found one center on 6,903 of the 7,200 images and used the midpoint for remaining cases. The crop treatment trades context and resolution for focus. RGB retained useful information in this protocol, and center masking removed useful signal. The diagnostic cannot identify how much of that signal comes from liquid color, nozzle geometry, lighting or artifacts. In D06, 15,686 of 28,800 corner regions met the low-saturation gate. Material can occupy neutral image corners and the blank-patch pattern may itself encode coverage. D06 is a background-dominated proxy with limited evidence of residual label information. The corpus-prior treatment also changes the number of unique fit images seen per epoch, so its penalty cannot be attributed to imbalance alone. All diagnostic conditions are single-seed screens.
