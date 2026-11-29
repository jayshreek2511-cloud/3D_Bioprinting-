# Duplicate-aware evaluation feasibility

The official release has 232 exact groups, 42 bridging its published train and test folders. All verified overlap is synthetic line. Exact identity is sufficient to exclude the group from cross-partition comparisons or place the whole group together. Retain a local audit mapping to every affected image.

Phase 2 independently screened the 2,400-image baseline subset. Indexed 64-bit difference hashes use seven bands with eight right-angle rotation/reflection variants. For Hamming radius ≤6 a shared band is guaranteed within the tested transforms. Arbitrary rotations, crop changes and timing shifts can still evade retrieval. Distances are specific to this implementation, including 96 px resize and area interpolation.

| Radius | Candidate pairs | Cross-folder pairs | Cross-folder, different class | Largest connected component |
|---|---:|---:|---:|---:|
| 0 | 4,852 | 1,649 | 1,007 | 237 |
| 3 | 57,572 | 18,773 | 11,949 | 978 |
| 6 | 279,335 | 91,612 | 59,624 | 2,345 |

At radius 3, 9,298 pairs also matched without alignment. A 192-pair cross-folder screen used phase correlation, limited translation and a tolerant edge-overlap score after the best hash transform. Median edge agreement was 0.621. The shortlist includes strong contour matches and false matches driven by centered rings, simple geometry and uniform backgrounds. Distance zero means equal hash under a transform. Shared raw frame, run or bake requires stronger evidence. Cross-class candidates are an explicit signal of ambiguity. Transitive closure at radius 6 absorbs nearly the full sample and is unsuitable as a run proxy.

Use these evidence levels for a future split.

1. Source IDs with logged parent links support run-level and augmentation-family grouping.
2. Byte or decoded-pixel identity supports duplicate exclusion or whole-group placement.
3. Photometrically aligned edges plus localized matching details support manual similarity review. Use this as a threshold sensitivity analysis and suspect quarantine, with independent annotation of representative pairs.
4. Unverified perceptual neighbors remain candidates. Report threshold and component size sensitivity. Do not certify real test independence from such groups.

Keep a separately acquired real cohort locked before model selection if the source IDs remain unavailable. Separate by run and session. Keep synthetic bake variants together and exclude known exact matches crossing a test boundary. Report macro F1, per-class recall and cluster intervals at the run level. Reserve independent real groups for calibration. No new final split was created.
