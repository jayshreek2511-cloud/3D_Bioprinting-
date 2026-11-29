# Master Phase 8A report

**The original Transformer suggestion received a preliminary architecture screen and a credible test of one coarse final-layer head.** An intermediate spatial test with a true non-attention token mixer remains open. The three matched H02 versus H01 real-infill gains motivate that limited follow-up. They do not identify the source of the gain.

The audit indexed 85 reports across the previous seven phases, verified 21 historical runs, and reconstructed H predictions from nine saved checkpoints. All 36 matching checks agreed with archived confusion matrices. The implementation trace used lightweight forward passes. No models were trained. The official test stayed reserved.

| Evidence | Implication |
| --- | --- |
| Phase 3 B03 frozen ViT-S/14 and B04 scratch hybrid | Useful screens of two concrete recipes with unmatched pretraining and capacity. |
| Phase 4 H02 versus H01 and H03 | Strongest matched historical comparison. H02 had only 16 final-layer tokens. H03 matches head capacity closely but averages away spatial tokens before its MLP. |
| Real infill | H02 minus H01 +1.74 percentage points across three positive pairs. H02 minus H03 +1.22 points with a seed interval spanning zero. |
| Native 224 px shape test | Both trained hybrid heads reject native-size position grids. DINOv2 handles 224 by interpolation, but its local experiment used 126 px. |
| Dataset and simulation | Feasible controlled within-release and simulator studies. Physical acquisition and human review are not prerequisites for the proposed experiments. |

- [Original project](ORIGINAL_PROJECT_RECONSTRUCTION.md)
- [Experiment inventory](TRANSFORMER_EXPERIMENT_INVENTORY.md)
- [Fairness](ARCHITECTURE_COMPARISON_FAIRNESS.md)
- [Spatial tokenization](SPATIAL_TOKENIZATION_AUDIT.md)
- [Pattern and class evidence](PATTERN_SPECIFIC_TRANSFORMER_RESULTS.md)
- [Candidate architectures](CANDIDATE_ARCHITECTURES.md)
- [Dataset constraints](DATASET_CONSTRAINTS.md)
- [Targeted literature](TARGETED_TRANSFORMER_LITERATURE.md)
- [Proposed experiments](PROPOSED_EXPERIMENTS.md)
- [Research decision](RESEARCH_DIRECTION_DECISION.md)
- [Executive handoff](EXECUTIVE_SUMMARY_FOR_CHATGPT.md)

[Architecture paths](figures/architecture_paths.png) · [Progress](PHASE8A_PROGRESS.md)
