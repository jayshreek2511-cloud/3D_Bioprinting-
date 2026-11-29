# Prediction error audit

The inventory covers Phases 3–5 and lists source file, cohort, ID/label/pattern fingerprint, and logit availability. Phases 3 and 4 saved hard predictions in the audited CSVs. Phase 5 saved logits. Matching requires identical image IDs, labels and pattern. Smoke runs are inventoried and excluded from summaries. Reused images across phases can be compatible even if cohort names differ. Repeated results and optimizer seeds may be dependent. The broad archive frequency is descriptive and weights each included run equally. The separate strong reference screen uses exactly three compatible seeds and 600 distinct evaluation images.

| Cohort labels | Images | Runs | All correct | All incorrect |
| --- | --- | --- | --- | --- |
| provisional_real, real | 600 | 242 | 11 | 0 |
| synthetic | 600 | 31 | 30 | 7 |
| phase4_trajectory, trajectory_base | 56 | 211 | 0 | 0 |
| palette_held_palette, phase4_palette | 18 | 211 | 0 | 0 |
| new_base | 107 | 195 | 0 | 0 |
| new_held_palette | 107 | 195 | 0 | 0 |
| new_zoom | 107 | 195 | 0 | 0 |
| calibration | 300 | 195 | 27 | 3 |
| evaluation | 600 | 195 | 52 | 1 |

| Pattern | Images | All 3 correct | All 3 incorrect | Any wrong at confidence ≥0.90 | Seed disagreement | Good→Over | Over→Good | Under→Good |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| line | 300 | 275 | 4 | 10 | 22 | 2 | 0 | 2 |
| infill | 300 | 224 | 13 | 41 | 64 | 10 | 12 | 10 |

Directed errors in the second table use the ensemble argmax. “Correct” means agreement with the nominal command label. High-confidence errors and seed disagreement are flags for review. They cannot establish ambiguity or label error. The per-cohort CSVs include per-image error and disagreement rates and directed counts.

Phase 3 architectures were compared using same-seed pairs on exactly matched image IDs. B01 is the ordinary custom CNN, B02 is pretrained ResNet18, B03 is the frozen DINOv2 linear probe, and B04 is the hybrid. Architecture contrasts include the corresponding preprocessing and fitting recipes.

| Architecture arm A | Arm B | Domain | Disagreement |
| --- | --- | --- | --- |
| B01 | B02 | real | 23.4% |
| B01 | B02 | synthetic | 31.8% |
| B01 | B03 | real | 27.8% |
| B01 | B03 | synthetic | 30.7% |
| B01 | B04 | real | 24.4% |
| B01 | B04 | synthetic | 22.8% |
| B02 | B03 | real | 14.2% |
| B02 | B03 | synthetic | 28.6% |
| B02 | B04 | real | 23.2% |
| B02 | B04 | synthetic | 29.4% |
| B03 | B04 | real | 27.0% |
| B03 | B04 | synthetic | 29.4% |

[Analyst contact sheet](../figures/analyst_error_contact_sheet.jpg) · [File inventory](../manifests/archive_prediction_inventory.csv)
