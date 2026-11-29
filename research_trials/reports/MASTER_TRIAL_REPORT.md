# Master trial report

Phase 3 completed the scale and transition sweeps, verified a pilot synthetic dataset, ran the strong baselines and shortcut screens, and compared the planned geometry, counterfactual, ordinal and pattern-conditioned learning variants. All training used fixed, small manifests. The official test folder remains reserved. The original audit, baseline and Blender asset were preserved.

| Experiment | Result and decision |
|---|---|
| A. Simulation | Seven scales, three FLIP settings and 45 learning bakes. Six early line projections were empty and rejected. Infill area can reverse as scale rises. Matched local and downstream behavior varies with step direction and path position. |
| B. Visibility and history | Twelve Cryptomatte passes gave 0.959 median IoU with the liquid-projection mask at scale 3. The initial and retry export errors remain in logs. Material age and per-pass overlap remain unavailable. |
| C. Dataset | 1,257 valid 128 × 128 renders and 399 distinct mesh hashes. Bake groups and held palette are documented. Exact RGB and mesh overlaps across partitions were zero. |
| D. Evaluation | 6,000 fit and 1,200 provisional development images came from the official train folder only. Known exact groups were excluded, and 313 development rows were flagged in near-duplicate sensitivity. No independent real-run claims. |
| E. Baselines | Three seeds for all B01–B04. Pretrained ResNet18 gave 0.848 mean F1. DINOv2, the custom CNN and hybrid results are reported with seed variation and fixed protocol. |
| F. Shortcuts | Seven matched views/samplers. Center masking and grayscale/edge reductions hurt in this screen. Background-only gating and natural-prior replacement sampling include confounds. |
| G1–G4. Novel trials | Mask and width supervision help some held synthetic measures. Controlled augmentation collapsed under the natural mix. Class balancing restored differentiation but consistency traded geometry and provisional real performance for palette accuracy. Ordinal gains concentrate in steady frames. Pattern gains depend on the head and evaluation slice. |
| G5. History-aware learning | Postponed due to unresolved material-lineage targets and real-available inference information. |
| H. Human annotation | Pending. Both independent 48-case sheets are blank. The unsent author draft was retained locally. |
| I. Trial matrix | T01–T16 reviewed. No architecture selected. |

The most defensible next experiments are independent real-run collection, genuine blinded geometry annotation, and multi-path synthetic replication of the width/mask and temporal results. The simulation provides useful matched interventions, while held appearance and provisional real results limit conclusions from learned invariance.

## Evidence index

- [Repeated simulation](REPEATED_SIMULATION.md) and [transition analysis](TRANSITION_ANALYSIS.md)
- [Geometry supervision validity](GEOMETRY_SUPERVISION_VALIDITY.md) and [synthetic pilot dataset](SYNTHETIC_PILOT_DATASET.md)
- [Evaluation protocol](EVALUATION_PROTOCOL.md) and [baseline comparison](BASELINE_COMPARISON.md)
- [Shortcut diagnostics](SHORTCUT_DIAGNOSTICS.md) and [novel learning](NOVEL_METHOD_TRIALS.md)
- [T01–T16 matrix](UPDATED_RESEARCH_TRIAL_MATRIX.md) and [executive summary](EXECUTIVE_SUMMARY_FOR_CHATGPT.md)
- [Reproduction commands](../scripts/REPRODUCE.md), [figures](../figures/), [local results](../results/) and [manifests](../manifests/)

The official inputs and source scene come from Kelly, Sergis, Ventura i Blanco, Mason and Daly. Synthetic previews are rendered variants from their editable scene. [Official imagery](https://zenodo.org/records/13939763) · [Official software](https://zenodo.org/records/13981630)

The 61 model runs consumed 126.1 cumulative seconds of measured run time, about 0.035 hours. This is summed pipeline wall time with some overlap, rather than a hardware utilization counter. The CPU bake-stage sum for the 45 learning bakes was 1,917 seconds. Full dataset training and broad parameter searches were outside this screen.
