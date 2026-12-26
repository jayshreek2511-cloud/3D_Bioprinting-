# Statistical findings

COMPLETED paired reanalysis of 122,380 saved official predictions and the new matched development panel. The official analysis is retrospective. It was not used for model selection. Each prediction row was joined and checked by image ID.

| Saved official comparison | F1 difference (pp) | 95% image CI (pp) | A correct/B wrong | A wrong/B correct |
| --- | --- | --- | --- | --- |
| Swin_51 − Mobile_51 | 0.308 | [0.203, 0.410] | 2229 | 1830 |
| Swin_51 − R18_51 | 0.777 | [0.674, 0.888] | 2558 | 1616 |
| Mobile_51 − R18_51 | 0.470 | [0.358, 0.576] | 2478 | 1935 |

These are marginal 95% paired image-bootstrap intervals, using 2,000 multinomial resamples of the joint label/prediction counts. The same image-level resampling also yields accuracy and class-recall differences. Exact McNemar tests use discordant correctness. Results are conditional on the fixed checkpoints and assume independent images. They do not establish run-level significance. The original manuscript reports its own prespecified simultaneous 97.5% intervals; these new exploratory intervals do not replace them.

Phase 15 attention at 4 × 4 exceeded static mixing in all three seeds, averaging +1.616 pp overall and +1.449 pp on infill. DANN at weight 0.1 averaged −1.141 pp against mixed training. These are shared-development seed contrasts. Phase 14 distillation had opposite signs across two seeds, −5.614 and +3.540 pp on development. seed_contrasts.csv and seed_summary.csv retain individual values, means, SDs and ranges where available.

Phase 15 heads retained aggregate metrics and confusion matrices, so paired image-level intervals for those heads cannot be reconstructed. Three optimizer seeds do not supply independent test datasets. Physical print-run IDs remain unknown. All new intervals and subgroup comparisons are exploratory and unadjusted for multiple comparisons.
