# Adaptive CNN–Transformer inference

Use compatible seed-51 Phase 8C validation-selected checkpoints before fitting Phase 9 models. Every arm used the same 2,000 fit IDs, validation roster and development images. Existing archived predictions were reused. Mobile's missing calibration logits were recovered from its verified checkpoint. Positive scalar temperatures use 600 separate real calibration images. For each CNN and escalation target, confidence, entropy and margin thresholds are selected on calibration only. Select the signal by calibration macro F1. Every signal and achieved evaluation escalation is shown.

| Policy | Type | Achieved route | Overall F1 | Infill F1 | Defects→Good | Corrected | New errors | Good route | Under route | Over route | Line route | Infill route |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R18 | standalone | 0.0% | 0.884 | 0.835 | 8.9% | 0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Mobile | standalone | 0.0% | 0.887 | 0.841 | 4.6% | 0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Swin | standalone | 0.0% | 0.917 | 0.873 | 6.4% | 0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| R18_ensemble | ensemble | 100.0% | 0.915 | 0.871 | 6.7% | 74 | 12 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| R18_confidence_10 | routing_sensitivity | 8.8% | 0.904 | 0.861 | 7.4% | 49 | 9 | 13.3% | 7.6% | 5.4% | 6.8% | 10.8% |
| R18_entropy_10 | routing_sensitivity | 9.6% | 0.905 | 0.861 | 7.5% | 52 | 10 | 14.4% | 8.2% | 6.0% | 7.5% | 11.6% |
| R18_margin_10 | cascade | 9.2% | 0.905 | 0.865 | 7.2% | 52 | 9 | 13.9% | 7.9% | 5.9% | 6.7% | 11.8% |
| R18_confidence_20 | routing_sensitivity | 19.4% | 0.917 | 0.878 | 6.5% | 88 | 21 | 29.4% | 16.2% | 12.6% | 14.8% | 24.0% |
| R18_entropy_20 | cascade | 19.0% | 0.916 | 0.875 | 6.4% | 85 | 21 | 29.1% | 15.6% | 12.3% | 14.9% | 23.1% |
| R18_margin_20 | routing_sensitivity | 19.4% | 0.918 | 0.878 | 6.3% | 90 | 22 | 28.6% | 16.3% | 13.2% | 14.5% | 24.3% |
| R18_confidence_30 | routing_sensitivity | 27.3% | 0.919 | 0.879 | 6.2% | 99 | 28 | 40.3% | 20.8% | 20.7% | 21.8% | 32.8% |
| R18_entropy_30 | cascade | 27.6% | 0.918 | 0.879 | 6.2% | 98 | 29 | 41.4% | 20.8% | 20.4% | 22.2% | 32.9% |
| R18_margin_30 | routing_sensitivity | 27.5% | 0.919 | 0.879 | 6.3% | 99 | 28 | 40.0% | 21.4% | 20.9% | 21.8% | 33.1% |
| R18_confidence_50 | routing_sensitivity | 51.7% | 0.921 | 0.879 | 6.1% | 112 | 37 | 70.5% | 37.8% | 47.0% | 46.4% | 57.1% |
| R18_entropy_50 | routing_sensitivity | 51.9% | 0.921 | 0.879 | 6.1% | 112 | 38 | 70.2% | 37.8% | 47.7% | 46.9% | 56.9% |
| R18_margin_50 | cascade | 51.4% | 0.920 | 0.877 | 6.2% | 111 | 39 | 70.0% | 37.8% | 46.4% | 45.9% | 56.9% |
| R18_confidence_75 | cascade | 74.4% | 0.917 | 0.874 | 6.3% | 112 | 45 | 89.8% | 59.4% | 73.9% | 71.7% | 77.0% |
| R18_entropy_75 | routing_sensitivity | 74.4% | 0.917 | 0.874 | 6.3% | 112 | 45 | 89.8% | 59.5% | 73.7% | 71.7% | 77.0% |
| R18_margin_75 | routing_sensitivity | 74.7% | 0.917 | 0.874 | 6.3% | 112 | 45 | 90.4% | 59.5% | 74.2% | 72.4% | 77.0% |
| Mobile_ensemble | ensemble | 100.0% | 0.925 | 0.883 | 5.0% | 98 | 25 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Mobile_confidence_10 | routing_sensitivity | 11.1% | 0.910 | 0.864 | 5.0% | 67 | 24 | 23.5% | 4.9% | 4.7% | 7.8% | 14.3% |
| Mobile_entropy_10 | cascade | 9.0% | 0.901 | 0.856 | 5.0% | 45 | 18 | 18.9% | 3.0% | 5.3% | 6.5% | 11.6% |
| Mobile_margin_10 | routing_sensitivity | 11.4% | 0.911 | 0.864 | 5.0% | 70 | 25 | 23.8% | 5.4% | 5.0% | 7.9% | 14.9% |
| Mobile_confidence_20 | routing_sensitivity | 19.8% | 0.919 | 0.876 | 4.9% | 93 | 33 | 40.8% | 8.7% | 9.9% | 14.9% | 24.7% |
| Mobile_entropy_20 | cascade | 19.2% | 0.918 | 0.873 | 4.7% | 89 | 30 | 39.7% | 7.8% | 10.2% | 14.5% | 24.0% |
| Mobile_margin_20 | routing_sensitivity | 18.9% | 0.919 | 0.877 | 4.8% | 94 | 33 | 38.8% | 8.7% | 9.0% | 14.2% | 23.5% |
| Mobile_confidence_30 | cascade | 29.6% | 0.922 | 0.880 | 5.4% | 111 | 45 | 57.4% | 12.9% | 18.5% | 23.2% | 36.0% |
| Mobile_entropy_30 | routing_sensitivity | 29.6% | 0.921 | 0.879 | 5.4% | 109 | 45 | 57.6% | 12.7% | 18.6% | 23.7% | 35.6% |
| Mobile_margin_30 | routing_sensitivity | 29.3% | 0.922 | 0.880 | 5.4% | 110 | 45 | 57.0% | 13.5% | 17.6% | 22.6% | 36.1% |
| Mobile_confidence_50 | cascade | 49.2% | 0.922 | 0.877 | 5.7% | 116 | 51 | 81.9% | 22.3% | 43.4% | 43.1% | 55.3% |
| Mobile_entropy_50 | routing_sensitivity | 49.6% | 0.922 | 0.877 | 5.7% | 116 | 51 | 81.9% | 22.2% | 44.7% | 43.9% | 55.3% |
| Mobile_margin_50 | routing_sensitivity | 48.6% | 0.922 | 0.877 | 5.7% | 116 | 51 | 81.1% | 22.6% | 42.2% | 42.6% | 54.7% |
| Mobile_confidence_75 | cascade | 74.6% | 0.918 | 0.874 | 6.2% | 118 | 60 | 96.4% | 44.5% | 82.9% | 70.6% | 78.6% |
| Mobile_entropy_75 | routing_sensitivity | 74.6% | 0.918 | 0.874 | 6.2% | 118 | 60 | 96.4% | 44.2% | 83.0% | 70.6% | 78.5% |
| Mobile_margin_75 | routing_sensitivity | 74.7% | 0.918 | 0.874 | 6.2% | 118 | 60 | 97.0% | 45.4% | 81.5% | 71.1% | 78.2% |

Escalation replaces the CNN probability vector with Swin's vector. Standalone ensembles average both calibrated vectors. Corrected and new errors are relative to the first CNN's original class on escalated images.

| First model | Target % | Matched achieved rate | Random p2.5 F1 | Random median | Random p97.5 | Oracle overall F1 | Oracle infill F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R18 | 10 | 9.2% | 0.884 | 0.887 | 0.890 | 0.940 | 0.905 |
| R18 | 20 | 19.0% | 0.886 | 0.890 | 0.895 | 0.940 | 0.905 |
| R18 | 30 | 27.6% | 0.888 | 0.893 | 0.899 | 0.940 | 0.905 |
| R18 | 50 | 51.4% | 0.895 | 0.901 | 0.906 | 0.940 | 0.905 |
| R18 | 75 | 74.4% | 0.904 | 0.909 | 0.913 | 0.940 | 0.905 |
| Mobile | 10 | 9.0% | 0.886 | 0.889 | 0.893 | 0.948 | 0.916 |
| Mobile | 20 | 19.2% | 0.888 | 0.893 | 0.898 | 0.948 | 0.916 |
| Mobile | 30 | 29.6% | 0.889 | 0.896 | 0.902 | 0.948 | 0.916 |
| Mobile | 50 | 49.2% | 0.895 | 0.902 | 0.908 | 0.948 | 0.916 |
| Mobile | 75 | 74.6% | 0.904 | 0.910 | 0.915 | 0.948 | 0.916 |

The random summary uses 100 seeded masks per target at the selected route's achieved count. The label-informed oracle prioritizes correctable errors and provides a bound on attainable accuracy given the two model predictions and route count. Its macro F1 is descriptive and need not be the F1 optimum. The oracle is unavailable at inference. Detailed per-image probabilities and outcomes are retained.

[Routing predictions](results/routing_predictions.csv.gz) · [Accuracy and latency](ACCURACY_LATENCY_PARETO_ANALYSIS.md)
