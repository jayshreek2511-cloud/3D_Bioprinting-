# P. Research decision and execution gates

1. **Fine resolution.** Test 14 × 14 versus pooled 7 × 7 with the same intermediate CNN tensor and nonlinear local branch. Native 224 px is fixed across arms. This is the most direct way to separate grid detail from backbone or input changes.
2. **Attention.** Compare against a parameter-matched static cross-token mixer on the identical grid. The archived pooled MLP is a useful historical control for capacity but cannot answer this question.
3. **Infill.** Measure paired real-infill macro F1 and the treatment-by-pattern contrast. Retain real line, per-class and directed errors as safeguards.
4. **2,000-image condition.** Use the verified cohort. Require preregistered primary evidence before spending on additional variants. The primary paper claim should be scoped to task-fit count and shared pretraining.
5. **Data efficiency.** Expand only predesignated contrasts using balanced nested budgets. Claim efficiency only if the matched-budget and equivalent-performance criteria are met. Keep evaluation independent of architecture selection.
6. **Publication.** Proceed with a comparative study if the mechanism can be distinguished, or if precise negative evidence would bound a plausible effect. Do not promote a headline result from a weak, single-cohort retrospective win.

Proposed preregistration gate for a primary positive result is a **+1.0-point mean** real-infill macro F1 gain, at least **four of five** paired optimizer seeds positive on the primary training draw, descriptive paired evidence against a zero gain, same mean direction across the other subset draws, and no greater than **1.0-point** real-line deterioration or rise in defective→Good errors. Evaluate the infill-specific claim using the paired difference in treatment effects. State uncertainty for both contrasts, including the sensitivity to the evaluation subset. These are proposed decision thresholds and should be fixed before scoring.

Separate development selection from reporting. If staging is required, use only validation evidence for conditional rollout, lock all evaluation contrasts and technical rules first, and score the preassigned evaluation together. Pair simulation geometry changes and appearance controls by bake. Any future broad model search or architecture picked by evaluation needs a new within-release holdout for confirmation and still cannot establish run independence.

**Current decision:** freeze this feasibility roster as a proposal, preserve pretrained ResNet18 as the reference, and keep the spatial and attention hypotheses open. No training was initiated and no methodology or novelty claim was finalized.
