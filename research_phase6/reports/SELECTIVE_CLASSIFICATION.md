# Selective extrusion assessment

Actions are accept as Good, flag as defective, and refer. Confidence rejection thresholds come from calibration score quantiles of the target coverage. Defect subtype is the larger of probabilities for Under and Over when an image is flagged. Asymmetric decisions use separate thresholds on calibrated Good probability. Calibration grid search first meets the coverage target using the minimum covered count, then minimizes empirical error cost using a 5:1 defect-acceptance to Good-flag ratio. This ratio is illustrative. Conventional controls use argmax without referral or a single cost-tuned binary threshold with no referral. Pooled temperature is fit for NLL first. Decision thresholds are a separate calibration step.

| Cal. coverage target | Policy | Eval. coverage | Referred | Acted binary error | Acted 3-class error | Defects accepted | Good flagged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 | confidence | 50.8% | 49.2% | 0.3% | 0.3% | 0.2% | 0.0% |
| 0.5 | asymmetric | 53.2% | 46.8% | 0.3% | 0.3% | 0.2% | 0.0% |
| 0.5 | pattern_threshold | 52.2% | 47.8% | 0.6% | 0.6% | 0.2% | 0.5% |
| 0.7 | confidence | 74.3% | 25.7% | 2.0% | 2.0% | 0.8% | 3.0% |
| 0.7 | asymmetric | 71.8% | 28.2% | 2.3% | 2.3% | 0.2% | 4.5% |
| 0.7 | pattern_threshold | 70.2% | 29.8% | 3.1% | 3.1% | 1.2% | 4.0% |
| 0.8 | confidence | 81.2% | 18.8% | 3.1% | 3.1% | 1.2% | 5.0% |
| 0.8 | asymmetric | 78.3% | 21.7% | 4.7% | 5.1% | 0.2% | 10.5% |
| 0.8 | pattern_threshold | 82.3% | 17.7% | 3.8% | 3.8% | 1.5% | 6.5% |
| 0.9 | confidence | 90.8% | 9.2% | 5.1% | 5.3% | 3.0% | 8.0% |
| 0.9 | asymmetric | 91.7% | 8.3% | 13.5% | 14.2% | 0.2% | 36.5% |
| 0.9 | pattern_threshold | 90.8% | 9.2% | 5.3% | 5.5% | 3.2% | 8.0% |
| 0.95 | confidence | 91.5% | 8.5% | 5.3% | 5.5% | 3.2% | 8.0% |
| 0.95 | asymmetric | 94.5% | 5.5% | 15.5% | 16.4% | 0.2% | 43.5% |
| 0.95 | pattern_threshold | 92.5% | 7.5% | 6.1% | 6.3% | 3.5% | 10.0% |
| binary_no_referral | binary_no_referral | 100.0% | 0.0% | 19.8% | 20.8% | 0.2% | 59.0% |
| argmax_no_referral | argmax_no_referral | 100.0% | 0.0% | 9.0% | 9.3% | 6.0% | 15.0% |

Defects accepted divides by all 400 nominal defect images. Good flagged divides by all 200 nominal Good images. Acted error divides by the number of decisions made. Nominal class proportions are balanced by design and may differ from acquisition prevalence. At nominal 80% coverage, pooled confidence covers 68.5% of Good, 87.5% of Under and 87.5% of Over. Full class and pattern coverage for every policy is in the metrics. Coverage transfers imperfectly from calibration to evaluation. The confidence policy reached 91.5% at 95% calibration target, so its result describes the achieved coverage.

## Direct check of the Phase 5 low-data result

These are separate decisions without referral, using the same calibration rule and cohorts as Phase 5. Strong reference scores are averaged across three archived seeds and D05 across five. Achieved rates can differ despite common calibration targets. Training budgets and sources differ. This comparison quantifies the size of the reference operating problem and cannot isolate a training treatment.

| Cal. false rejection target | B06 eval. false rejection | B06 eval. false acceptance | D05 eval. false rejection | D05 eval. false acceptance |
| --- | --- | --- | --- | --- |
| 5.0% | 4.3% | 14.7% | 6.3% | 51.5% |
| 10.0% | 7.8% | 9.7% | 12.9% | 38.4% |
| 20.0% | 20.7% | 4.8% | 24.9% | 26.2% |

At 80% calibration coverage, the asymmetric policy accepts fewer nominal defects than pooled confidence while flagging more nominal Good images. High-coverage cost tuning disproportionately flags Good. Thresholds quantify image-level comparisons relative to nominal labels. Their workload and safety implications need independent run-level evaluation and a defensible error-cost model.
