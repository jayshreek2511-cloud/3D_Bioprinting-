# Phase 8A addendum, sections K–P

The verified Phase 8A result supports a focused spatial question. H02 used a **4 × 4 final feature grid**. Infill macro F1 improved on all three paired seeds against both global pooling and the pooled MLP, by **+1.74** and **+1.22 percentage points** on average. The overall real gain versus global pooling was **+0.19 points**, with a seed interval from −1.92 to +2.30 points. That experiment did not isolate attention from spatial access because the MLP pooled before mixing. No Phase 8A investigation was repeated.

**Feasible now:** the archived official train partition supplies separate rosters for 2,000 real evaluation images, 600 real validation images and 600 real calibration images. Three disjoint fit pools each contain a balanced 2,000-image subset and nested learning-curve sizes. Checks verified release-file hashes and screened exact identity and perceptual proximity. These are image-level partitions. Printing-run and augmentation-parent independence remain unresolved.

**Scientific value:** the study can separate what comes from finer spatial representation, what comes from adaptive attention, and whether either changes nominal infill outcomes or the number of task-specific training images needed. Simply combining a CNN and Transformer does not establish that contribution.

The replacement attachment ends at section J. This addendum maps K–P to the topics and six hypotheses in the follow-up message.

| Section | Deliverable |
| --- | --- |
| K | [Small-data protocol](K_SMALL_DATA_PROTOCOL.md) |
| L | [Data-efficiency design](L_DATA_EFFICIENCY.md) |
| M | [Split feasibility and limits](M_SPLIT_FEASIBILITY.md) |
| N | [Scientific significance](N_RESEARCH_SIGNIFICANCE.md) |
| O | [Publication feasibility and prior work](O_PUBLICATION_FEASIBILITY.md) |
| P | [Research decision and execution gates](P_RESEARCH_DECISION.md) |

[Verified provisional image roster](manifests/provisional_cohorts.csv) · [Counts](results/cohort_counts.csv) · [Overlap sensitivity](results/overlap_sensitivity.csv) · [Progress](PHASE8A_ADDENDUM_PROGRESS.md)
