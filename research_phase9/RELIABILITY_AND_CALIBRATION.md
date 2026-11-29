# Reliability and calibration

Fit one positive scalar temperature per checkpoint on the 600-image calibration set. Ensembles average probabilities across seeds. ECE uses ten equal-width bins and Brier uses the summed three-class squared error. Risk–coverage uses the final maximum confidence. Referral decisions lock calibration quantiles. The false rejection/acceptance comparison separately applies Good-probability operating thresholds estimated on calibration Good images.

| Arm | Probability setting | NLL | Brier | ECE | AURC |
| --- | --- | --- | --- | --- | --- |
| Mobile_scale_100000_51_s1440 | raw | 0.107 | 0.053 | 0.007 | 0.004 |
| Mobile_scale_100000_51_s1440 | scaled | 0.106 | 0.053 | 0.005 | 0.004 |
| Mobile_scale_100000_52_s2160 | raw | 0.106 | 0.055 | 0.013 | 0.003 |
| Mobile_scale_100000_52_s2160 | scaled | 0.109 | 0.055 | 0.014 | 0.003 |
| Mobile_scale_100000_53_s720 | raw | 0.123 | 0.063 | 0.007 | 0.004 |
| Mobile_scale_100000_53_s720 | scaled | 0.122 | 0.063 | 0.006 | 0.004 |
| Mobile_scale_10000_51_s360 | raw | 0.181 | 0.092 | 0.025 | 0.008 |
| Mobile_scale_10000_51_s360 | scaled | 0.170 | 0.091 | 0.011 | 0.008 |
| Mobile_scale_10000_52_s720 | raw | 0.194 | 0.088 | 0.029 | 0.007 |
| Mobile_scale_10000_52_s720 | scaled | 0.160 | 0.084 | 0.010 | 0.007 |
| Mobile_scale_10000_53_s360 | raw | 0.178 | 0.090 | 0.029 | 0.009 |
| Mobile_scale_10000_53_s360 | scaled | 0.168 | 0.089 | 0.020 | 0.009 |
| R18_scale_100000_51_s2160 | raw | 0.132 | 0.069 | 0.011 | 0.006 |
| R18_scale_100000_51_s2160 | scaled | 0.132 | 0.069 | 0.010 | 0.006 |
| R18_scale_100000_52_s2160 | raw | 0.129 | 0.067 | 0.009 | 0.005 |
| R18_scale_100000_52_s2160 | scaled | 0.133 | 0.068 | 0.014 | 0.005 |
| R18_scale_100000_53_s2160 | raw | 0.125 | 0.066 | 0.006 | 0.005 |
| R18_scale_100000_53_s2160 | scaled | 0.125 | 0.066 | 0.007 | 0.005 |
| R18_scale_10000_51_s1440 | raw | 0.291 | 0.117 | 0.039 | 0.015 |
| R18_scale_10000_51_s1440 | scaled | 0.218 | 0.111 | 0.009 | 0.015 |
| R18_scale_10000_52_s1440 | raw | 0.285 | 0.120 | 0.048 | 0.012 |
| R18_scale_10000_52_s1440 | scaled | 0.208 | 0.110 | 0.010 | 0.012 |
| R18_scale_10000_53_s1440 | raw | 0.266 | 0.110 | 0.041 | 0.013 |
| R18_scale_10000_53_s1440 | scaled | 0.197 | 0.103 | 0.011 | 0.013 |
| Swin_scale_100000_51_s2160 | raw | 0.096 | 0.050 | 0.008 | 0.003 |
| Swin_scale_100000_51_s2160 | scaled | 0.098 | 0.050 | 0.010 | 0.003 |
| Swin_scale_100000_52_s2160 | raw | 0.089 | 0.044 | 0.008 | 0.002 |
| Swin_scale_100000_52_s2160 | scaled | 0.086 | 0.044 | 0.004 | 0.002 |
| Swin_scale_100000_53_s1440 | raw | 0.089 | 0.046 | 0.008 | 0.002 |
| Swin_scale_100000_53_s1440 | scaled | 0.088 | 0.046 | 0.008 | 0.002 |
| Swin_scale_10000_51_s1440 | raw | 0.212 | 0.079 | 0.034 | 0.007 |
| Swin_scale_10000_51_s1440 | scaled | 0.139 | 0.072 | 0.011 | 0.007 |
| Swin_scale_10000_52_s360 | raw | 0.161 | 0.078 | 0.017 | 0.007 |
| Swin_scale_10000_52_s360 | scaled | 0.150 | 0.079 | 0.011 | 0.007 |
| Swin_scale_10000_53_s720 | raw | 0.189 | 0.084 | 0.029 | 0.009 |
| Swin_scale_10000_53_s720 | scaled | 0.155 | 0.080 | 0.006 | 0.009 |
| Mobile_100000_ensemble | raw | 0.091 | 0.047 | 0.013 | 0.003 |
| Mobile_100000_ensemble | scaled | 0.092 | 0.047 | 0.012 | 0.003 |
| Mobile_10000_ensemble | raw | 0.144 | 0.076 | 0.011 | 0.006 |
| Mobile_10000_ensemble | scaled | 0.143 | 0.076 | 0.012 | 0.006 |
| R18_100000_ensemble | raw | 0.103 | 0.053 | 0.016 | 0.004 |
| R18_100000_ensemble | scaled | 0.102 | 0.053 | 0.015 | 0.004 |
| R18_10000_ensemble | raw | 0.183 | 0.090 | 0.016 | 0.009 |
| R18_10000_ensemble | scaled | 0.174 | 0.089 | 0.023 | 0.009 |
| Swin_100000_ensemble | raw | 0.076 | 0.040 | 0.008 | 0.002 |
| Swin_100000_ensemble | scaled | 0.077 | 0.040 | 0.009 | 0.002 |
| Swin_10000_ensemble | raw | 0.131 | 0.064 | 0.011 | 0.006 |
| Swin_10000_ensemble | scaled | 0.126 | 0.064 | 0.019 | 0.006 |

| Ensemble | Cal. coverage | Eval. coverage | Acted error | Defects accepted | Good flagged | Good referral | Under referral | Over referral | Line referral | Infill referral |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mobile_100000_ensemble | 0.5 | 47.4% | 0.0% | 0.0% | 0.0% | 77.5% | 39.7% | 40.5% | 38.3% | 66.9% |
| Mobile_100000_ensemble | 0.7 | 68.5% | 0.1% | 0.0% | 0.1% | 60.3% | 19.3% | 15.0% | 15.8% | 47.3% |
| Mobile_100000_ensemble | 0.8 | 77.5% | 0.4% | 0.1% | 0.7% | 48.6% | 10.2% | 8.7% | 8.2% | 36.8% |
| Mobile_100000_ensemble | 0.9 | 88.8% | 0.9% | 0.4% | 1.5% | 23.8% | 4.2% | 5.4% | 3.2% | 19.1% |
| Mobile_100000_ensemble | 0.95 | 95.2% | 1.5% | 0.8% | 2.7% | 9.0% | 2.2% | 3.0% | 1.2% | 8.3% |
| Mobile_100000_ensemble | 1.0 | 100.0% | 2.6% | 1.7% | 4.5% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Mobile_10000_ensemble | 0.5 | 49.6% | 0.1% | 0.0% | 0.1% | 76.8% | 36.3% | 38.0% | 40.6% | 60.1% |
| Mobile_10000_ensemble | 0.7 | 69.7% | 0.4% | 0.0% | 0.7% | 54.1% | 19.2% | 17.7% | 17.8% | 42.9% |
| Mobile_10000_ensemble | 0.8 | 80.1% | 0.9% | 0.5% | 1.0% | 37.0% | 13.0% | 9.6% | 8.6% | 31.2% |
| Mobile_10000_ensemble | 0.9 | 90.0% | 1.8% | 1.3% | 2.1% | 17.7% | 7.3% | 5.1% | 3.4% | 16.7% |
| Mobile_10000_ensemble | 0.95 | 95.0% | 3.3% | 2.3% | 4.6% | 9.6% | 2.8% | 2.4% | 1.7% | 8.2% |
| Mobile_10000_ensemble | 1.0 | 100.0% | 5.0% | 3.5% | 7.6% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| R18_100000_ensemble | 0.5 | 50.4% | 0.1% | 0.0% | 0.1% | 73.0% | 32.4% | 43.4% | 35.4% | 63.8% |
| R18_100000_ensemble | 0.7 | 71.2% | 0.2% | 0.1% | 0.3% | 50.2% | 17.4% | 18.8% | 13.0% | 44.6% |
| R18_100000_ensemble | 0.8 | 81.6% | 0.6% | 0.3% | 0.7% | 30.6% | 11.7% | 12.9% | 8.0% | 28.8% |
| R18_100000_ensemble | 0.9 | 89.7% | 1.0% | 0.8% | 1.0% | 15.7% | 7.5% | 7.7% | 5.4% | 15.2% |
| R18_100000_ensemble | 0.95 | 94.2% | 1.8% | 1.7% | 1.5% | 9.0% | 4.0% | 4.2% | 3.2% | 8.3% |
| R18_100000_ensemble | 1.0 | 100.0% | 3.1% | 2.8% | 3.7% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| R18_10000_ensemble | 0.5 | 51.4% | 0.5% | 0.1% | 0.6% | 74.7% | 45.1% | 25.8% | 41.3% | 55.8% |
| R18_10000_ensemble | 0.7 | 71.2% | 0.7% | 0.2% | 1.0% | 47.7% | 25.5% | 13.2% | 20.2% | 37.4% |
| R18_10000_ensemble | 0.8 | 80.0% | 1.1% | 0.5% | 1.5% | 33.1% | 17.8% | 8.9% | 12.0% | 27.9% |
| R18_10000_ensemble | 0.9 | 89.9% | 2.6% | 1.7% | 3.3% | 17.7% | 8.7% | 3.9% | 6.4% | 13.8% |
| R18_10000_ensemble | 0.95 | 94.5% | 3.7% | 2.4% | 5.1% | 9.4% | 5.5% | 1.7% | 3.1% | 8.0% |
| R18_10000_ensemble | 1.0 | 100.0% | 5.9% | 4.2% | 8.8% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Swin_100000_ensemble | 0.5 | 48.0% | 0.0% | 0.0% | 0.0% | 78.7% | 39.4% | 37.8% | 30.5% | 73.5% |
| Swin_100000_ensemble | 0.7 | 68.1% | 0.0% | 0.0% | 0.0% | 56.4% | 21.0% | 18.3% | 10.0% | 53.8% |
| Swin_100000_ensemble | 0.8 | 79.6% | 0.3% | 0.1% | 0.3% | 42.4% | 9.7% | 9.0% | 4.2% | 36.6% |
| Swin_100000_ensemble | 0.9 | 89.8% | 0.6% | 0.3% | 0.7% | 20.4% | 4.9% | 5.4% | 2.6% | 17.9% |
| Swin_100000_ensemble | 0.95 | 94.7% | 0.8% | 0.5% | 1.0% | 9.4% | 2.7% | 3.8% | 1.5% | 9.1% |
| Swin_100000_ensemble | 1.0 | 100.0% | 2.8% | 2.3% | 3.6% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Swin_10000_ensemble | 0.5 | 51.3% | 0.2% | 0.1% | 0.1% | 67.9% | 43.6% | 34.5% | 29.0% | 68.4% |
| Swin_10000_ensemble | 0.7 | 69.5% | 0.5% | 0.3% | 0.4% | 51.1% | 21.0% | 19.5% | 13.7% | 47.4% |
| Swin_10000_ensemble | 0.8 | 79.5% | 0.8% | 0.6% | 0.6% | 34.5% | 15.0% | 11.9% | 8.5% | 32.4% |
| Swin_10000_ensemble | 0.9 | 90.2% | 1.6% | 1.4% | 1.2% | 15.3% | 8.1% | 5.9% | 4.0% | 15.5% |
| Swin_10000_ensemble | 0.95 | 95.2% | 2.4% | 2.3% | 2.2% | 6.7% | 4.6% | 2.9% | 2.0% | 7.5% |
| Swin_10000_ensemble | 1.0 | 100.0% | 3.9% | 3.8% | 3.9% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

| Archived cascade | NLL | Brier | ECE | AURC | Coverage at 80% target | Acted error | Defects accepted | Good flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R18_entropy_20 | 0.265 | 0.140 | 0.012 | 0.023 | 82.5% | 4.8% | 3.0% | 5.2% |
| R18_entropy_30 | 0.257 | 0.135 | 0.017 | 0.022 | 79.7% | 4.3% | 2.9% | 4.0% |

Cohort labels are nominal commands. The denominator for defective acceptance includes all nominal defect images, including referrals. The acceptance/rejection curves do not measure operational harm or independent real-world transfer. See the complete policy results and per-seed data.

[Risk–coverage and false rejection plots](figures/reliability.png) · [Detailed calibration and errors](results/study.json)
