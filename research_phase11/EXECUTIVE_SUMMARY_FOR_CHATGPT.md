# Phase 11 executive summary

Standalone Swin-Tiny seed 51 recorded **95.375% accuracy** and **95.240% macro F1** on 122,380 readable official test images. After excluding exact duplicate groups, it scored **95.372% accuracy** and **95.235% macro F1** on 122,290 images. The primary test macro F1 differed from the exposed seed-51 development result by -3.712 percentage points.

ResNet18 (51) comparison +0.777 pp, 97.5% CI [+0.660, +0.905], supports Swin superiority under the predefined criterion. MobileNetV3-Large (51) comparison +0.308 pp, 97.5% CI [+0.187, +0.429], supports Swin superiority under the predefined criterion. Real line scored 98.391% macro F1 and real infill 96.096%. The exact-filtered sensitivity and additional dHash exclusions are separate from the prespecified released benchmark.

The model and all referral cutoffs were frozen before official access. Phase 10's rejected cascade remains a comparative latency result. Data, weights and pixels are excluded from the share bundle. Per-image logits and the frozen roster reproduce the final scores. Acquisition-run independence, observed defects and physical safety remain unresolved.
