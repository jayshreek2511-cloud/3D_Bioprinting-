# Leakage and robustness sensitivity

All 15,200 train-origin release-file hashes were reverified. New roster IDs, raw hashes, decoded hashes and dHashes are disjoint from tracked original train/Phase 3/Phase 5 history. The inherited Addendum reports document the 30 strict separation comparisons. All three 4,000-image fit pools are mutually disjoint at the recorded file/hash level and each smaller budget is a prefix of its pool. No underlying run or augmentation-parent independence is assumed.

The declared sensitivity filters use the nearest dHash to any image among the common primary 2,000 fit IDs. Every primary arm uses the identical mask. All distances of 3 or less were excluded during original roster construction. Radius 4 and 6 were declared before opening evaluation. The tighter sets may shift composition and imperfectly proxy overlap. Similarity alone cannot recover shared acquisition.

| Cohort | Remaining | Line | Infill | Overall rank | Infill rank |
| --- | --- | --- | --- | --- | --- |
| full | 2000 | 1000 | 1000 | R18 > M03 > M04 > M02 > M01 > M05 | R18 > M05 > M04 > M02 > M03 > M01 |
| exclude_dhash_le4 | 1945 | 967 | 978 | R18 > M03 > M04 > M02 > M01 > M05 | R18 > M05 > M04 > M02 > M03 > M01 |
| exclude_dhash_le6 | 1576 | 747 | 829 | R18 > M03 > M04 > M02 > M01 > M05 | R18 > M04 > M05 > M02 > M03 > M01 |

| Filter | Fine vs coarse attention infill pp | Fine vs coarse static infill pp | Fine attention vs static infill pp | Coarse attention vs static infill pp | Fine attention vs R18 infill pp |
| --- | --- | --- | --- | --- | --- |
| full | -0.34 | +0.15 | -0.96 | -0.47 | -3.21 |
| exclude_dhash_le4 | -0.27 | +0.09 | -0.95 | -0.59 | -3.15 |
| exclude_dhash_le6 | -0.13 | -0.01 | -1.05 | -0.93 | -3.14 |

This sensitivity targets the primary matched run. Learning curves retain the fixed evaluation roster and report training-subset variation. The official test remains reserved.

[Per-image nearest fit hash](results/evaluation_leakage_flags.csv) · [Frozen overlap audit](manifests/overlap_sensitivity.csv)
