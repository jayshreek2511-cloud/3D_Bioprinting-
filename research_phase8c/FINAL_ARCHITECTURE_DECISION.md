# Final architecture decision

**Swin cleared the practical classification and subset gates on the exposed cohort. Keep R18 as the reporting benchmark and weigh the measured compute and reliability trade-off before external deployment.** Swin led mean overall F1 and Swin led mean infill F1 at the validation-selected checkpoints. These comparisons use a previously exposed development cohort.

| Arm versus R18 | Overall pp | Line pp | Infill pp | Defective→Good pp | Passes advancement gate |
| --- | --- | --- | --- | --- | --- |
| DeiT | -0.87 | +1.27 | -3.07 | +1.35 | False |
| Swin | +2.96 | +3.71 | +2.19 | -1.78 | True |
| Mobile | +1.90 | +2.60 | +1.18 | -2.55 | False |
| M02 | -3.34 | -2.82 | -3.87 | +3.58 | False |

1. **Fully pretrained Transformers.** DeiT changed overall F1 by -0.87 pp and infill by -3.07 pp versus R18. Overall improved on 0/3 paired seeds. Swin changed overall F1 by +2.96 pp and infill by +2.19 pp versus R18. Overall improved on 3/3 paired seeds. The practical criteria and seed intervals are in the architecture comparison.
2. **Compact models.** DeiT differed from Mobile by -2.77 overall points and -4.24 infill points. It led Mobile on 0/3 overall seed pairs. M02 differed from Mobile by -5.24 overall points and -5.05 infill points. It led Mobile on 0/3 overall seed pairs. Interpret these results alongside measured batch-1 and batch-64 latency and peak memory. Parameter count alone is insufficient.
3. **Longer training.** M02 vs R18 changed from -14.05 pp at 360 to -3.89 pp at 1,440 on overall F1. DeiT vs R18 changed from +2.09 pp at 360 to -0.92 pp at 1,440 on overall F1. Swin vs R18 changed from +6.71 pp at 360 to +1.40 pp at 1,440 on overall F1. This shows whether the relative ranking depended on duration under the chosen recipes. Phase 8C compares pretrained systems and does not isolate the Phase 8B attention-versus-static effect.
4. **Image efficiency.** For Swin versus R18 the infill effects at matched image budgets were 500: +3.36 points. 1000: +1.16 points. 2000: +0.68 points. 4000: +0.65 points. The same real-count and synthetic-count pairing supports this mixture only.
5. **Consistency.** Swin led R18 on infill in 2/3 subset draws at 2,000 images and 1,440 matched updates. The gate also requires gains under paired seeds and limits directed-risk harm.
6. **Practical compute.** At batch 1, Swin used 11.05 ms of warmed GPU time and 12.43 ms end to end, versus 2.17 and 3.20 ms for R18. The additional batch-64 and memory measurements bound the hardware trade-off. No deployment-side latency requirement was supplied.

No further architecture search was launched. Provenance remains unresolved. No official test images were opened.
