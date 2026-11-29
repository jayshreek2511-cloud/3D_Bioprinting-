# Official test integrity audit

The released archive lists **122,380 official test images**, against the expected 122,380. The local image count was 122,380. The audit checked local file bytes and native RGB decoding against the archived fingerprints before inference. There were 0 missing paths, 0 additional paths and 0 changed readable files. Decode status counts were readable 122,380. The leaked-group sensitivity removes every exact-group test member as specified in the lock. The released benchmark incorporates all readable released images.

| Stratum | Released inventory | Readable | Exact-filtered |
| --- | --- | --- | --- |
| real/infill/good | 38,831 | 38,831 | 38,815 |
| real/infill/over | 14,865 | 14,865 | 14,861 |
| real/infill/under | 13,219 | 13,219 | 13,219 |
| real/line/good | 9,047 | 9,047 | 9,041 |
| real/line/over | 3,255 | 3,255 | 3,255 |
| real/line/under | 3,157 | 3,157 | 3,157 |
| synthetic/infill/good | 3,971 | 3,971 | 3,971 |
| synthetic/infill/over | 10,141 | 10,141 | 10,139 |
| synthetic/infill/under | 3,571 | 3,571 | 3,569 |
| synthetic/line/good | 3,837 | 3,837 | 3,837 |
| synthetic/line/over | 13,733 | 13,733 | 13,721 |
| synthetic/line/under | 4,753 | 4,753 | 4,705 |
 
| Margin | Released inventory | Readable | Exact-filtered |
| --- | --- | --- | --- |
| real | 82,374 | 82,374 | 82,348 |
| synthetic | 40,006 | 40,006 | 39,942 |
| line | 37,782 | 37,782 | 37,716 |
| infill | 84,598 | 84,598 | 84,574 |
| good | 55,686 | 55,686 | 55,664 |
| under | 24,700 | 24,700 | 24,650 |
| over | 41,994 | 41,994 | 41,976 |

| Duplicate key | Test images in any group | Groups repeated in test | Members repeated in test | Cross-split test images | Cross-split groups |
| --- | --- | --- | --- | --- | --- |
| sha256 | 90 | 25 | 50 | 44 | 42 |
| decoded_sha256 | 90 | 25 | 50 | 44 | 42 |

The original source authors reported performance on the release's outer holdout. A separate audited public CNN baseline reported 352 correct out of 480 official-test subset images, with ordered CSV labels matching its script. Its predictions lack image IDs and checkpoints. Exposure by those studies means independent confirmation here is limited to the new frozen methodology's selection and scoring process. Public release directories indicate augmentation but lack image-to-source, acquisition-run, video and augmentation ancestry. Exact SHA checks and dHash cannot create that provenance.

[Audited official manifest](manifests/official_test.csv.gz) · [Integrity totals](results/integrity.json) · [Original release](https://zenodo.org/records/13939763) · [Source paper](https://doi.org/10.1002/adfm.202424553)
