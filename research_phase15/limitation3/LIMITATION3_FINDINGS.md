# Uncertainty and selective prediction
Status — COMPLETED for saved-logit evaluation on real development and archived synthetic simulation. No Swin retraining or official-test threshold fitting was performed.

The Phase 10 frozen seed-51 logits were aligned by image ID with the 600-image calibration and 2,000-image real development manifests. Calibration was randomly split into 300 temperature-fit and 300 threshold/conformal-fit images (seed 1501). The archived synthetic simulation is a separate 321-image population. It is not pooled with real evaluation.

Temperature 1.248144 was fitted by minimizing NLL. Positive uniform temperature preserves the argmax. On real development, ECE (10 equal-width bins) changed from 0.6846% to 0.4725%, NLL from 0.038376 to 0.036667 and Brier from 0.017751 to 0.017659. Accuracy remained 98.950% and macro F1 98.952%. The paired image bootstrap 95% interval for scaled minus raw NLL was [-0.005140, 0.001034]; independent-image resampling may underestimate uncertainty for related images.

At the calibration 80% confidence target, real development coverage was 79.30%, with 2 incorrect accepted images out of 1,586 (selective risk 0.1261%). Marginal conformal coverage was 89.9% and 95.6% at nominal 90% and 95%. Class-conditional coverage was 90.45% and 96.2%. See selective.csv, class_policy.csv, conformal.csv and error_detection.csv for subgroup results and policy diagnostics.

Synthetic simulation showed substantially worse calibration: raw ECE 30.3945%, scaled 26.7499%, and NLL 1.23713 to 1.07272. Marginal conformal coverage fell to 13.396% and 26.790%; class-conditional coverage was 2.49% and 27.10%. These are separate distribution-shift results. See simulation/ for all thresholds, curves and subgroup tables.

Thresholds for confidence, entropy and margin were fitted only on calibration. Higher confidence is eligible for automated classification in this offline simulation; other cases are referred. Error-detection metrics and accepted F1 are reported in the CSV files. Marginal split-conformal guarantees require exchangeability of calibration and future examples; class-conditional coverage additionally requires exchangeability within each class. Arbitrary distribution shift violates those assumptions. No physical, manufacturing, clinical or closed-loop safety is established.
