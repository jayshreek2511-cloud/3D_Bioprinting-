# Research direction decision

| Question | Answer |
| --- | --- |
| 1. Was the original suggestion adequately investigated? | It was adequately screened to show that the architecture label alone did not yield a robust overall gain. The frozen DINOv2 probe, scratch hybrid and coarse final-grid head do not cover the spatial question behind the suggestion. |
| 2. Were previous comparisons fair? | Phase 3 was fair as a shared-data recipe screen, with important pretraining and capacity differences. Phase 4 was well matched for comparing its tested heads, but H03 pooled before its MLP and cannot isolate adaptive attention versus static spatial token mixing. |
| 3. Are meaningful hypotheses untested? | Yes. Equal-grid attention versus non-attention, intermediate grid resolution, and dependence on complementary context or nozzle-relative alignment remain unresolved. |
| 4. Is multiscale modeling justified? | As a conditional hypothesis. The all-seed positive infill contrast, negative line contrast against pooling, and distinct deposition contexts warrant testing finer features first. No existing result establishes a multiscale benefit. |
| 5. Can the existing dataset support a computational contribution? | Yes. A carefully matched comparative study, with frozen official-train development cohorts, multiple seeds, duplicate sensitivity and grouped simulator counterfactuals, is feasible without printer access or reviewers. Limit interpretation to nominal image-label and simulation evidence. |
| 6. Three most promising experiments | Intermediate-grid resolution with identical local processing, attention versus a true same-grid token mixer, then conditional fine/coarse fusion and a static control. |
| 7. Unsupported publication claims | First Transformer or first uncertainty-aware system in bioprinting, architecture-wide superiority, independent real-run or material transfer, physical deposition accuracy, real-camera nozzle calibration, human ambiguity rates, closed-loop performance and operating safety. |

Retain pretrained ResNet18 and its ensemble as references. The Phase 4 infill pattern is a reason to preserve a narrow Transformer question. The proposed experiments remain unexecuted, and the final methodology and novelty claims remain open.
