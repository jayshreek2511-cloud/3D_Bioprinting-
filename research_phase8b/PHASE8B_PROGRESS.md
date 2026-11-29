# Phase 8B progress

- Read the Phase 8A and addendum reports. Reuse the fixed train-origin roster.
- Verified an RTX PRO 4500 Blackwell with 32,623 MiB and approximately 748 GB free on C: before starting.
- Budgeted up to 7 GPU-hours initially for the primary, efficiency, and inference runs, against the 24-hour soft limit. The smoke test will refine this estimate before full training.

- Reverified all 15,200 train-origin file hashes and copied the frozen roster and composition tables. The three training masters are disjoint file selections from one release, with nested prefixes inside each. They are not separate acquisitions.
- Primary smoke tests passed for six arms, with 16 and 196 native-derived spatial positions and same-grid head parameter gaps of 128 and 26.
- Completed the 18 primary fits. Validation fixed M02 and M04 as the efficiency and diagnostic controls alongside full R18.
- The fusion gate passed in two seed pairs. The shared-head F01/F02 smoke and six gated fits completed with the same 2,000 images, paired updates and checkpoint rule.
- Efficiency fits cover all four budgets, three disjoint subset draws and two optimizer seeds. The late-stage lock verifies checkpoint, roster, sampling and analysis signatures before evaluation.
 

- Completed all 90 locked fits, including 18 primary fits, 66 additional efficiency fits and six gated fusion fits.
- Sealed all checkpoint and sample-draw identities before evaluation inference. Completed 2,000-image evaluation, predeclared dHash sensitivities, calibration and held-render diagnostics, and report generation.
- Deferred architecture-specific continuation, different search schedules, cross-scale attention and new simulation. All originally planned matched comparisons completed. No official test, new physical printing or human review was used.

