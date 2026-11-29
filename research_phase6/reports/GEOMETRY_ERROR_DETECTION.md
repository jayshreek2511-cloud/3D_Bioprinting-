# Geometry as an error-detection signal

The Phase 5 zoom audit supplied validated projected width-to-bore measurements on 56 eligible base-image geometries, from 10 bakes on straight and arc routes. The response is disagreement with the nominal command label of the B06 seed-42 prediction. 35 of 56 are errors by that definition. Geometry is the projected ratio and its absolute distance from one. No measurements from real imagery were used.

| Nominal class | Count | Median ratio | Classifier disagreements |
| --- | --- | --- | --- |
| good | 12 | 0.878 | 12 |
| under | 22 | 0.755 | 1 |
| over | 22 | 1.129 | 22 |

| Signal | Error AUROC | Error AP |
| --- | --- | --- |
| raw_confidence | 0.961 | 0.968 |
| confidence | 0.698 | 0.854 |
| geometry | 0.707 | 0.738 |
| combined | 0.815 | 0.872 |
| combined shuffled, median [2.5%, 97.5%] | 0.682 / 0.569 / 0.815 | 0.843 / 0.785 / 0.895 |

The three fitted comparators use standardized logistic regression and hold out one full bake at a time. Scaling is fit within each train split. The shuffle comparison permutes the ratio in fit and held data separately within each outer split for 100 fixed-seed replicates. The ranges describe those permutations. The raw confidence ranking is a fixed baseline and requires no fit. Combining geometry with the fitted confidence model improved pooled AUROC relative to that fitted comparator. It reached approximately the upper end of the shuffled AUROC distribution, with AP inside that distribution. The simple raw confidence ranking performed better on both metrics. The high concentration of failures by nominal class and the restriction to two line trajectories limit interpretation. Geometry yielded no demonstrated incremental advantage over the practical raw confidence baseline. Real validation requires blinded geometry observations and calibrated independent runs.
