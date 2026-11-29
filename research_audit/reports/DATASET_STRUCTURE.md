# Dataset structure

Counts come from the complete ZIP64 central directory. The release contains 610,696 JPEG entries across 24 leaves, one 6,148-byte .DS_Store nonimage file, and 38 explicit directory entries. Total compressed payload is 6,368,604,402 bytes and total expanded payload is 6,477,654,560 bytes. Parent folders encode domain, pattern, train/test, and class for every JPEG.

| Domain | Pattern | Good | Under | Over | Total |
|---|---|---:|---:|---:|---:|
| Real | Infill | 193,078 | 68,520 | 72,176 | 333,774 |
| Real | Line | 45,166 | 15,562 | 16,182 | 76,910 |
| Synthetic | Infill | 17,052 | 19,542 | 51,812 | 88,406 |
| Synthetic | Line | 19,748 | 26,386 | 65,472 | 111,606 |
| Total | | 275,044 | 130,010 | 205,642 | 610,696 |

Totals are 410,684 real, 200,012 synthetic, 422,180 infill, 188,516 line, 488,316 train and 122,380 test. Good dominates the real infill stratum, while Over dominates both synthetic strata. Report macro metrics and stratified performance to avoid letting the dominant strata determine the conclusion.

Every JPEG is under an augmented directory. The released augmentation example rotates, mirrors, shifts hue, crops, downsizes, and writes a crop-only version. It fails to increment the output counter after saving the crop-only version, so the next source's first variant overwrites that index if this exact implementation was used. Some images may therefore be crop-only. Sequential filenames and directory names do not identify transformations, raw parents, or exact proportions. Run, material, camera, nozzle, source video and scene identifiers need independent provenance. The article's experimental setup is collection-level information.

All 610,696 release JPEGs and all 2,400 baseline images decoded to 224 × 224 RGB (1:1). No mismatched JPEG signatures or unreadable images were identified. A release-wide header scan found no EXIF, XMP, ICC, Photoshop APP13 or JPEG comment markers. The folder labels are the sole image-associated metadata this audit could recover. [Official dataset](https://zenodo.org/records/13939763)

