# Combined reliability

All candidates were fit to nominal multiclass error using only the existing 300 calibration images. We used five fixed folds stratified by nominal label and pattern. Standardization and logistic fitting were within each training fold, with L2 regularization and C = 1. We compared four confidence-containing candidate sets, a feature-only comparator, and an equal-weight standardized sum. Candidate selection among the four learned combinations used out-of-fold AURC. The winner for the ensemble was **confidence stability**. The winner was refit once on all calibration images. All candidates are shown for transparency. The provisional 600-image cohort was used for comparison only.

| Model | Score | Calibration OOF AURC | Eval. error AUROC | Eval. error AP | Eval. error AURC |
| --- | --- | --- | --- | --- | --- |
| seed42 | distribution | 0.033 | 0.857 | 0.317 | 0.020 |
| seed42 | confidence_distribution | 0.048 | 0.856 | 0.392 | 0.022 |
| seed42 | confidence_stability | 0.050 | 0.892 | 0.397 | 0.017 |
| seed42 | confidence_distribution_stability | 0.046 | 0.859 | 0.373 | 0.021 |
| seed42 | confidence_distribution_stability_disagreement | 0.037 | 0.918 | 0.483 | 0.013 |
| seed42 | equal_z | 0.037 | 0.863 | 0.379 | 0.020 |
| ensemble | distribution | 0.037 | 0.833 | 0.199 | 0.017 |
| ensemble | confidence_distribution | 0.043 | 0.907 | 0.368 | 0.010 |
| ensemble | confidence_stability | 0.026 | 0.911 | 0.379 | 0.009 |
| ensemble | confidence_distribution_stability | 0.042 | 0.908 | 0.361 | 0.010 |
| ensemble | confidence_distribution_stability_disagreement | 0.038 | 0.907 | 0.348 | 0.010 |
| ensemble | equal_z | 0.029 | 0.882 | 0.302 | 0.012 |

| Model | Strong individual comparison | Eval. AUROC | Eval. AP | Eval. AURC |
| --- | --- | --- | --- | --- |
| seed42 | msp | 0.895 | 0.430 | 0.016 |
| seed42 | ensemble_disagreement | 0.918 | 0.443 | 0.013 |
| seed42 | stability | 0.889 | 0.381 | 0.017 |
| ensemble | msp | 0.912 | 0.384 | 0.009 |
| ensemble | ensemble_disagreement | 0.893 | 0.326 | 0.011 |
| ensemble | stability | 0.835 | 0.241 | 0.016 |

The fixed seed-42 combined score improved AP relative to the disagreement score, but slightly worsened AURC. For the ensemble, ordinary confidence slightly outperformed the selected combination on nominal multiclass error AUROC, AP and AURC. The calibration-selected ensemble combination omits distribution distance. At 80% matched retrospective coverage it avoided one extra binary error among 480 acted images. At the 80% calibration target both policies made nine acted binary errors. These small differences do not establish an incremental contribution. The fitted weights and fold metrics are in the JSON. The binned reliability diagram shows error fractions against the predicted risk proxy and includes small bins for transparency.

[Error reliability diagram](figures/error_reliability.png) · [Per-image combination scores](results/per_image_combined.csv)
