# Phase 4 progress

- Read all prior reports and audited the relevant code and configurations.
- Replicated the Phase 3 six-epoch baseline and ran three-seed convergence comparisons, including scratch, frozen, partial and full fine-tuning.
- Reproduced the small-CNN counterfactual failure and extended seed 42 from 96 to 288 updates. Replayed objective gradients at saved checkpoints.
- Baked four authored routes after smoke tests. Validated the projected buffers, Cryptomatte samples and held trajectory/palette split separately.
- Ran source matching on the immutable official-train development assignment. Geometry, counterfactual, ordinal and matched-head trials use fixed budgets and recorded outcomes.
- Official test remains reserved. Independent real run provenance and reviewer annotations have not been recovered.

- Completed all matched arms and targeted confirmations. Longer Phase 3 learning recovered synthetic performance but did not resolve transfer. Tested a balanced overlap loss after observing weak projected mask prediction.
- Summarized paired-seed deltas and benchmarked the matched CNN/attention heads. Packaged reports, evidence and code with previous-phase assets, checkpoints and caches excluded.
