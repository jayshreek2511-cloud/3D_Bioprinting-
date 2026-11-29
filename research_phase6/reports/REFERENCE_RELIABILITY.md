# Strong reference reliability

Phase 4 B06 is the long-budget fully fine-tuned pretrained ResNet18 fitted to 6,000 real and official synthetic images collectively. The three restored checkpoints exactly reproduced archived development hard predictions on 1,200 images each. Phase 6 uses full-precision logits for 900 real images and 321 renders. It uses seed 42 as the fixed single-model reference, following the archive's representative-seed convention, and averages probabilities of seeds 42–44 for C05. No checkpoint was fitted or reselected. The frozen real cohort excludes IDs and decoded-exact matches to the Phase 3 fit and development cohort. Source-run and augmentation-parent overlaps remain unknown. Phase 5 already used the real cohorts for exploration. They are suitable for provisional comparisons.

| Method | Accuracy | Macro F1 | NLL | Brier | ECE | Error AUROC | Error AP | AURC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C01_max | 0.907 | 0.906 | 0.355 | 0.148 | 0.058 | 0.895 | 0.430 | 0.016 |
| C02_entropy | 0.907 | 0.906 | 0.355 | 0.148 | 0.058 | 0.895 | 0.434 | 0.016 |
| C03_margin | 0.907 | 0.906 | 0.355 | 0.148 | 0.058 | 0.895 | 0.429 | 0.016 |
| C04_temperature | 0.907 | 0.906 | 0.250 | 0.134 | 0.025 | 0.893 | 0.447 | 0.016 |
| C05_ensemble | 0.930 | 0.930 | 0.188 | 0.106 | 0.013 | 0.912 | 0.384 | 0.009 |
| ensemble_disagreement | 0.930 | 0.930 | 0.188 | 0.106 | 0.013 | 0.893 | 0.326 | 0.011 |
| pattern_temperature | 0.907 | 0.906 | 0.244 | 0.134 | 0.026 | 0.891 | 0.420 | 0.016 |

C01 uses maximum softmax probability, C02 entropy and C03 the top-two margin. Their class probabilities and categories are identical. C04 minimizes calibration NLL for one scalar temperature, 2.636, using 300 calibration images. C05 uses the equal-weight ensemble. Ensemble disagreement uses the mean KL divergence of seed probabilities from the ensemble mean. C06 MC dropout was postponed because the strong reference lacks a comparable dropout-trained checkpoint. A dropout-equipped custom CNN has a different architecture and training protocol.

Brier is mean summed three-class squared error. ECE uses 10 equal-width bins on [0,1], left closed except for the final bin, which includes 1. Top-label ECE compares maximum probability against nominal agreement. Classwise ECE compares predicted class probability against the corresponding one-versus-rest outcome. Error AP prevalence corresponds to each model's error rate. AURC is the mean cumulative nominal multiclass error over every image prefix sorted by increasing uncertainty. The retrospective rank curves differ from operating decisions whose thresholds were fixed on calibration.

| Classwise ECE | Good | Under | Over |
| --- | --- | --- | --- |
| C01_max | 0.058 | 0.027 | 0.039 |
| C04_temperature | 0.031 | 0.025 | 0.026 |
| C05_ensemble | 0.015 | 0.014 | 0.023 |
| pattern_temperature | 0.036 | 0.022 | 0.023 |

[Reliability diagrams](../figures/reliability.png) · [Risk–coverage curves](../figures/risk_coverage.png) · [Metrics and bin counts](../results/reliability.json)
