# Master Phase 4 report

The Phase 3 negative results were sensitive to optimization budget. The exact 96-update replay reproduced the controlled-color collapse in all three seeds. Extending seed 42 to 288 updates recovered held synthetic classification while real provisional transfer remained weak. Phase 4 used the replicated full-fine-tuning ResNet18, introduced genuine trajectory holdouts, and compared objectives at matched exposure counts.

| Experiment | What was verified | Interpretation |
|---|---|---|
| A. Audit | Three-seed 96-update replication, 288-update follow-up and gradient replay at saved checkpoints | Early optimization and embedding contraction explain part of the original result. Synthetic convergence failed to recover real transfer. |
| B. Baselines | 0.848 mean F1 exact six-epoch replication and 0.861 longer full tuning | Longer training gave a modest overall improvement. Scratch and frozen results were lower under their tested settings. |
| C. Sources | Real plus official synthetic 0.794, real only 0.762, real plus generated 0.754 at matched updates and fixed real eligibility | Official synthetic supplementation helps the small real pool. More generated examples alone have no demonstrated incremental real benefit. Equal-count substitution reduced scores. |
| D. Trajectories | 340 renders / 130 mesh hashes / 24 bakes across four authored paths | Arc and wide parallel bakes form held trajectories. Reserved bakes on fit paths support separate paired palette tests. Calibration remains open. |
| E. Geometry | Mixed width F1 0.741 real and 0.873 held trajectory versus 0.706 and 0.800 in E01 | Width merits independent validation, with a higher Good→Over rate. Projected BCE mask IoU was 0.001, so classification changes alone cannot demonstrate learned segmentation. |
| F. Pairs | F07 ranking F1 0.387 real / 0.826 held trajectory, compared with ordinary augmentation 0.389 / 0.831 | Ranking is competitive here. Ordinary augmentation is a strong control. No paired objective consistently preserves geometry, appearance and real discrimination. |
| G. Ordinal and pattern | Pattern embedding held-trajectory F1 0.889 versus 0.800. Pattern-specific heads real F1 0.734 with conflicting error changes. | Interpretation depends on known inference pattern, transitions, and the Good/Over error tradeoff. |
| H. Transformer | Real F1 0.911 pooling, 0.913 attention, 0.908 matched non-attention | No robust paired attention advantage. Nozzle-relative and history-aware attention remain pending. |
| I–J. Human input and decisions | Blank 48-case reviewer sheets and unsent author draft. T01–T16 evaluated against accuracy, error direction, cost, reproducibility and biological/physical interpretation limits. | No independent real-run claim and no final architecture selection. |

The 162 recorded fits and comparisons excluding smoke tests used approximately 2048.0 summed run seconds (0.57 hours). This is accumulated pipeline wall time and includes overlap, loading and evaluation. The official test folder was reserved and all original files were preserved. Established next evidence includes true run IDs or new independent real acquisition, genuine reviewer agreement, and replicated geometry advantages under a fixed error criterion.

## Evidence index

- [Implementation audit](IMPLEMENTATION_AUDIT.md) · [Pretrained replication](STRONG_BASELINES.md) · [Source ablations](DATA_SOURCE_ABLATION.md)
- [New trajectory set](TRAJECTORY_DIVERSITY.md) · [Geometry experiments](GEOMETRY_SUPERVISION.md) · [Counterfactual diagnosis](COUNTERFACTUAL_FAILURE_ANALYSIS.md)
- [Ordinal and pattern conditioning](ORDINAL_PATTERN_COMPARISON.md) · [Matched Transformer heads](MATCHED_TRANSFORMER_COMPARISON.md)
- [Independent real-run feasibility](INDEPENDENT_REAL_EVALUATION.md) · [Author request draft](AUTHOR_DATA_REQUEST_DRAFT.md)
- [Trial matrix](UPDATED_RESEARCH_TRIAL_MATRIX.md) · [Reproduction commands](../scripts/REPRODUCE.md) · [Figures](../figures/)

Trajectory previews use the official Blender scene from Kelly, Sergis, Ventura i Blanco, Mason and Daly with newly authored paths. [Original software](https://zenodo.org/records/13981630) · [Original data](https://zenodo.org/records/13939763)

