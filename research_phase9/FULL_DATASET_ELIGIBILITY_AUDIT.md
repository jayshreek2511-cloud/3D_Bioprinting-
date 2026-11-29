# Full dataset eligibility audit

| Stage | Files |
| --- | --- |
| Official train release | 488,316 |
| Excluded protected ID or exact content | 7,213 |
| Additional known exact-group records removed | 378 |
| Unreadable under earlier complete decode audit | 0 |
| Eligible | 480,725 |

The full archived manifest was processed in a train-only pass. Protected sets include tracked validation, calibration and development rosters plus a conservative exclusion of the entire original project train subset. Matching uses ID, raw SHA and decoded SHA. Train IDs flagged in the prior release-level exact-group audit were removed, including documented cross-reserved groups. Readability comes from the complete earlier decode census. Files opened for Phase 9 fitting were checked against their stored SHA and decoded. The official test was not opened.

| Source | Pattern | Nominal label | Eligible | Natural share |
| --- | --- | --- | --- | --- |
| real | infill | good | 153,252 | 31.9% |
| real | infill | over | 56,340 | 11.7% |
| real | infill | under | 54,343 | 11.3% |
| real | line | good | 35,162 | 7.3% |
| real | line | over | 11,986 | 2.5% |
| real | line | under | 11,460 | 2.4% |
| synthetic | infill | good | 12,814 | 2.7% |
| synthetic | infill | over | 41,396 | 8.6% |
| synthetic | infill | under | 15,703 | 3.3% |
| synthetic | line | good | 15,638 | 3.3% |
| synthetic | line | over | 51,455 | 10.7% |
| synthetic | line | under | 21,176 | 4.4% |

B01 retains all 4,000 ranked Phase 8C subset-82001 images. B02–B05 are master prefixes balanced over domain, pattern and nominal class to rounding. The full B06 catalogue is a superset with natural frequencies and a different composition. The release consists of processed and augmented images. Exact and perceptual checks cannot resolve printing runs or augmentation parents.

[Composition ledger](results/composition.csv) · [Nested roster](manifests/nested_balanced.csv.gz) · [Ordered full-catalogue IDs](manifests/full_eligible_ids.csv.gz)
