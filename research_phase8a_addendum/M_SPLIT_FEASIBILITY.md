# M. Split feasibility and provenance

The roster comes from 488,316 readable archived train entries. The smallest stratum after initial exclusions still contained 11,498 candidate images before dHash screening. The script preassigned holdouts before fit pools, used fixed random seeds and balanced quotas, excluded train-origin images known to belong to archive exact groups, and checked raw and decoded hashes against the original project's train sample and frozen Phase 3 and Phase 5 cohorts. Candidate dHash distance had to exceed 3 from all previously accepted images and 9,616 distinct historical dHashes. These were train-origin historical rows only. Phase 4 and Phases 6–7 reused the prior official real partitions. The selection did not read model errors, predictions or official test images.

| Partition | Verified count | Use |
| --- | --- | --- |
| Fit per subset draw | 2,000 primary, nested inside a 4,000 distinct-image pool | Model optimization. Three separate pools support subset variability. Smaller prefixes have 500 and 1,000. |
| Validation | 600 real, 100 per pattern × class cell | Diagnostics and any prespecified equal-budget development decisions. |
| Calibration | 600 real, 100 per pattern × class cell | Fit calibration or operating thresholds only. |
| Evaluation | 2,000 real, 1,000 per pattern, 333–334 per pattern × class cell | Held-out within-release comparison after freezing hypotheses and decisions. |

All 15,200 selected release files matched their recorded raw SHA-256. A separate exhaustive screen of selected dHashes verified minimum distance at least four across new partitions, within new partitions, and against the tracked historical cohorts. At a distance threshold of four, **55–71** evaluation images had at least one neighbor among a 2,000-image training draw. At six, **424–464** did. These are candidate neighbors, not confirmed duplicates. The narrow and broad thresholds can exclude similar-looking legitimate extrusion images and miss transformed copies. Report performance on the fixed full roster and a prespecified dHash ≤4 exclusion sensitivity, with ≤6 shown as a wider stress check. Keep the same evaluation IDs across arms within each comparison, including any union of exclusions across the draws compared. Report counts and label composition after filtering.

**Feasibility judgment:** file-level and recorded-hash separation is verified. Independent printing runs, parent crops, augmentations and materials are unverified. A release consisting of processed images cannot yield genuine run-level validation by hash screening alone. dHash-based sampling also changes which visual cases are represented. This evaluation supports a one-time comparison on separate within-release images under the frozen protocol. It does not estimate operational class prevalence or identify generalization to new printers, print runs or materials.

## Precision

For scale, at n = 1,000 per pattern, under independent images and about 10% paired correctness discordance, an idealized normal approximation gives a two-sided 95% half-width of about 2.0 points and an 80%-power detectable paired accuracy difference of about 2.8 points. For all 2,000 images these are about 1.4 and 2.0 points. This illustration is for paired **accuracy**, not macro F1 or the pattern interaction. It ignores unknown clustering and training variability. A 2,000-real-image evaluation is feasible and may still leave the Phase 4-sized infill effect unresolved. Use paired stratified resampling for descriptive F1 intervals and never count images, seeds or subset draws as independent printing runs.

[Selected file roster](manifests/provisional_cohorts.csv) · [Count audit](results/cohort_counts.csv) · [Pairwise sensitivity](results/overlap_sensitivity.csv) · [Selection and hash verification](scripts/feasibility.py)
