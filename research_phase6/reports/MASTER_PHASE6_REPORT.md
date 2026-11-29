# Master Phase 6 report

**The strongest archive evidence supports studying referral and its pattern-dependent error tradeoff.** The strong reference makes fewer nominal errors than the low-data Phase 5 model at comparable calibration targets. Its confidence still ranks errors well enough to reduce error by deferring some images. Independent observed labels and real run provenance remain essential.

Phase 1 established the release structure and provenance gap. Phase 2 supplied counterfactual rendering and review infrastructure. Phase 3 established the architecture screens and fixed official-train fit and development sets. Phase 4 verified the conventional long-budget ResNet18 checkpoints. Phase 5 failed to establish a stable per-image geometry supervision lift under its protocol and validated projected width-to-bore measurement in controlled renders. The source report inventory records 61 files across these phases.

Phase 6 reused three checkpoints, ran inference only, and used the Phase 5 frozen 300/600 real image cohorts plus 321 held synthetic renders. The archived prediction audit covers nine cohorts matched exactly by ID, label and pattern. The official test was reserved. Strong performance and selective reliability are measured on provisional samples with unknown run independence. The analysis found a line/infill reliability gap, overconfidence on held renders, and no incremental advantage from geometry over raw confidence on the eligible subset. The analyst-only error key is kept separate from the reviewer-only packet. No human results were recorded and no method was finalized.

## Reports

- [Prediction audit](PREDICTION_ERROR_AUDIT.md)
- [Blinded review](BLINDED_REVIEW_PROTOCOL.md)
- [Strong reference](REFERENCE_RELIABILITY.md)
- [Selective assessment](SELECTIVE_CLASSIFICATION.md)
- [Pattern reliability](PATTERN_SPECIFIC_RELIABILITY.md)
- [Simulation stress](SIMULATION_STRESS_TESTS.md)
- [Geometry](GEOMETRY_ERROR_DETECTION.md)
- [Real evaluation](INDEPENDENT_EVALUATION_READINESS.md)
- [Decision](RESEARCH_DIRECTION_DECISION.md)
- [Executive handoff](EXECUTIVE_SUMMARY_FOR_CHATGPT.md)
- [Literature](TARGETED_LITERATURE_REVIEW.md)

[Reproduction](../scripts/REPRODUCE.md) · [Progress and trial status](../PHASE6_PROGRESS.md)
