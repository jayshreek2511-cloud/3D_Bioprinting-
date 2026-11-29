# Master dataset audit

The official release contains **610,696 JPEGs**. The release is appropriate for classification and source/pattern analysis. The yield of independent printing experiments and the linkage from JPEGs to original frames or synthetic geometry remain unverified.

| Domain | Pattern | Good | Under | Over | Total |
|---|---|---:|---:|---:|---:|
| Real | Infill | 193,078 | 68,520 | 72,176 | 333,774 |
| Real | Line | 45,166 | 15,562 | 16,182 | 76,910 |
| Synthetic | Infill | 17,052 | 19,542 | 51,812 | 88,406 |
| Synthetic | Line | 19,748 | 26,386 | 65,472 | 111,606 |
| All | | 275,044 | 130,010 | 205,642 | 610,696 |

The official v1 CC BY 4.0 ZIP has 488,316 train and 122,380 test images, 38 explicit directories and one .DS_Store file. All 610,696 are in augmented directories. Individual augmentation status is unknown. The data are first-layer views through the build plate, split into real/synthetic, line/infill and three nominal extrusion conditions. The archive passed the published MD5 and size. All 610,696 images decoded at 224 × 224 RGB. The JPEG header scan found no supported embedded provenance markers. CRC-checked extraction completed for all 610,697 files and 38 explicit directory entries. The unmodified ZIP and extracted files are stored separately. [Zenodo dataset](https://zenodo.org/records/13939763)

## Findings that change research feasibility

- **Evaluation provenance is the main constraint.** Release and baseline development loaders split images after offline processing. Baseline train/test includes 340 dHash candidates with visually similar structure, and the same script's development split adds 284 fit/validation candidates. The baseline had zero exact file and decoded-pixel groups. The full release has 232 exact groups, including 42 across train/test, accounting for 44 images on each side. All cross-split groups are synthetic line. The direct screening found no confirmed exact overlap in real data.
- **The archived baseline is 73.33% on its 480-image mixed-domain outer test.** It has 75 Good↔Over mistakes. The preliminary 70.44% remains unsupported by the checked revision. The current script reconstructs 1,536 fit, 384 validation and 480 test images. The test set represents image folders of uncertain run independence.
- **Nozzle centers merit a pilot.** Twenty-two of 24 manually reviewed examples agreed approximately with the fixed-parameter OpenCV candidate center. The ten hand-measured usable line sections have apparent widths of 31–94 px. Real infill often obscures material separation. Ring identity and physical calibration remain unverified.
- **The authors released an editable Blender scene and generator.** The scene contains geometry, camera, lighting and a fluid domain. New logged counterfactual renders and continuous targets are possible in principle. Public JPEG-to-frame, scale, scene and pass linkage is unavailable. Simulation settings and approximate image geometry cannot establish physical flow.
- **The clearest initial trials** are independent-run split recovery, a center/boundary annotation agreement pilot, a pattern-conditioned baseline comparison, and a logged fixed-bake appearance intervention. No method or architecture was selected and no model training took place.

## Outputs

- [Original research](ORIGINAL_RESEARCH_SUMMARY.md)
- [Dataset structure](DATASET_STRUCTURE.md)
- [Baseline code](BASELINE_CODE_AUDIT.md)
- [Duplicates and leakage](DUPLICATE_LEAKAGE_AUDIT.md)
- [Nozzle geometry and ordinal feasibility](NOZZLE_GEOMETRY_FEASIBILITY.md)
- [Synthetic simulation](SYNTHETIC_SIMULATION_FEASIBILITY.md)
- [Domain gap](DOMAIN_GAP_ANALYSIS.md)
- [Methodology feasibility matrix](METHODOLOGY_FEASIBILITY_MATRIX.md)
- [Proposed protocol](PROPOSED_EVALUATION_PROTOCOL.md)
- [Executive handoff](EXECUTIVE_SUMMARY_FOR_CHATGPT.md)
- [Reproduction commands](../scripts/REPRODUCE.md)
- [Resource inventory](../manifests/resource_inventory.csv)
- [Dataset counts, including original folder split](../manifests/dataset_counts.csv)
- [Machine-readable audit summary](../manifests/audit_summary.json)
- [Dataset count plots](../figures/dataset_distribution_plots/)
- [Baseline examples and pilot figures](../figures/baseline/)
- [Release contact sheets](../figures/representative_contact_sheets/) · [Duplicate examples](../figures/duplicate_examples/) · [Nozzle overlays](../figures/nozzle_geometry_examples/) · [Polar transforms](../figures/polar_transform_examples/) · [Real versus synthetic](../figures/real_vs_synthetic_examples/)

## Evidence gaps

Publisher supplements and bioRxiv supplementary endpoint were inaccessible. Per-image print run, source video, source frame/crop parent, material ID, nozzle ID, camera ID, augmentation identity, emitter scale and original validation assignment remain unverified. No release-wide manual annotation was performed. Original versus augmented per-image counts, run counts, calibrated millimeter measurements, and independent evaluation manifests are therefore withheld. The archive stores only processed JPEGs plus .DS_Store. File and pixel match evidence and manually inspected similarities have different evidentiary weight.

All analyses used an isolated research_audit directory. The official archive and original code snapshots remained intact, and no data or weights were committed. Sample measurements and overlaid detections are explicitly flagged as exploratory. Full-image manifests remain local. The lightweight share ZIP includes reports, summary files, scripts and actual dataset-image examples.



## Figure attribution

Contact sheets and image overlays use crops from Kelly, Sergis, Ventura i Blanco, Mason and Daly, *Synthetic and real imagery of extrusion from bioprinter*, v1. The CC BY 4.0 originals were resized, labeled or overlaid for this audit. Figure names and sample manifests map examples back to the original images. [Dataset](https://doi.org/10.5281/zenodo.13939763) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)


## Local evidence files

- [Complete image manifest](../manifests/image_manifest.csv) with file and pixel SHA-256 and 64-bit dHash
- [Exact duplicate groups](../manifests/duplicate_groups.csv) and [sampled near-duplicate candidates](../manifests/release_near_duplicate_candidates.csv)
- [Release geometry sample](../manifests/geometry_sample_measurements.csv) and [pilot baseline widths](../manifests/baseline_sample/manual_width_results.csv)
- [Release appearance sample](../manifests/release_appearance_sample.csv)
- [Acquisition logs](../logs/download_logs/) and [execution logs](../logs/execution_logs/)
