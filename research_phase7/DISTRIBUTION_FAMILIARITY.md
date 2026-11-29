# Distribution familiarity

The frozen reference uses 512-dimensional global average pooling features from the archived fine-tuned ResNet18 members. Features are standardized within model using the 6,000 archived fit images only (3,000 real and 3,000 official synthetic). The held simulation is separately authored and was excluded. The Phase 5 real calibration and evaluation cohorts were excluded from all feature statistics. The Phase 7 reference reproduces all archived classifications and uses the same preprocessing. Recorded weights, epochs, and parity refer to identical files. The Phase 6 extraction used a different batch shape, and the largest observed full-precision logit difference was 0.00236 with complete argmax agreement.

Maximum softmax uncertainty is one minus top probability. Entropy uses the predictive class probabilities. Energy is negative log-sum-exp at temperature 1, averaged over member energies for the ensemble. Mahalanobis distance uses the nearest nominal-class centroid and a shared Ledoit–Wolf shrinkage covariance estimated on within-class fit residuals. The diagonal alternative regularizes the per-feature residual variance as 0.8 empirical variance plus 0.2. The nearest-neighbor signal is mean standardized Euclidean distance to five fit images. Feature distances are averaged across member-specific fits in the ensemble. Ensemble disagreement is mean KL from each predictive vector to the mean vector.

| Classifier | Score | Real error AUROC | Real error AP | Real error AURC | Base-render error AUROC | Base-render vs. real AUROC |
| --- | --- | --- | --- | --- | --- | --- |
| seed42 | msp | 0.895 | 0.430 | 0.016 | 0.890 | 0.789 |
| seed42 | entropy | 0.895 | 0.434 | 0.016 | 0.892 | 0.790 |
| seed42 | energy | 0.867 | 0.411 | 0.020 | 0.892 | 0.771 |
| seed42 | mahalanobis | 0.725 | 0.211 | 0.041 | 0.479 | 0.509 |
| seed42 | regularized_diagonal | 0.650 | 0.133 | 0.055 | 0.563 | 0.578 |
| seed42 | knn5 | 0.849 | 0.295 | 0.021 | 0.582 | 0.558 |
| seed42 | ensemble_disagreement | 0.918 | 0.443 | 0.013 | 0.877 | 0.690 |
| ensemble | msp | 0.912 | 0.384 | 0.009 | 0.867 | 0.758 |
| ensemble | entropy | 0.911 | 0.367 | 0.009 | 0.868 | 0.761 |
| ensemble | energy | 0.877 | 0.334 | 0.012 | 0.892 | 0.807 |
| ensemble | mahalanobis | 0.695 | 0.136 | 0.032 | 0.532 | 0.481 |
| ensemble | regularized_diagonal | 0.478 | 0.063 | 0.062 | 0.636 | 0.328 |
| ensemble | knn5 | 0.807 | 0.178 | 0.019 | 0.566 | 0.418 |
| ensemble | ensemble_disagreement | 0.893 | 0.326 | 0.011 | 0.833 | 0.690 |

Real error detection uses the 600 nominally labeled real development images. Render error detection uses the 107 original simulator renders and nominal simulation commands. Domain discrimination compares those 107 renders with the 600 real images and treats unfamiliarity as higher score. AUROC below 0.5 can indicate reverse ordering. The apparent domain signal depends on domain mixture and real/simulation composition, and the feature reference already includes official synthetic training images. Discriminating selected simulation renders from real images does not establish an ability to detect unreliable predictions on newly acquired real runs. Ensemble MSP ranked real errors better than every standalone ensemble feature distance.
