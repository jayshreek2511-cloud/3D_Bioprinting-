# Proposed experiments

These are proposed designs only. Their purpose is to distinguish spatial detail, content-dependent mixing and multiscale context in that order.

## Shared protocol

- Freeze the existing 6,000 fit IDs, split-by-domain/pattern/class details, image decoding and paired batch order. Use native RGB at 224 px for every arm in the controlled tests and one verified ImageNet ResNet18 start. Use a 224 px pooled baseline from the same code and budget. Keep the archived 128 px results as historical references.
- Use five prespecified seeds 51–55, matched Adam LR 0.0003, batch 64, 360 updates and no online augmentation. Use the final fixed update for primary results and log earlier curves without choosing a preferred evaluation checkpoint. If memory requires microbatching, use the same microbatch setting for every arm and record its BatchNorm implications. Check equal training exposure hashes. Keep the loss categorical. Give analogous heads matched dropout, residual paths and normalization. Target active head parameter matching within 5% and report MAC differences rather than claiming they were matched.
- Use the original 1,200 official development IDs to reproduce comparable strata, including 300 real line and 300 real infill images. Use the existing 600-image Phase 5 evaluation for a frozen secondary replication and its separate 300 calibration images only for predeclared policy thresholds if needed. Both real cohorts are exploratory. Keep the official test reserved. Run exact and prespecified near-duplicate sensitivity, with same membership across arms. Do not infer runs from perceptual similarity.
- Predeclare real-infill macro F1 as the primary slice given the retrospective H02 result. Report paired seed differences, real-line and all-real macro F1, per-class metrics and Good→Over and defective→Good. For any positive stage require at least +1.0 percentage point mean real-infill F1, four of five positive seeds, an exploratory paired seed interval above zero on the primary cohort, the same mean direction on the secondary cohort, and no greater than 1.0 point degradation in real line F1 or increase in defective→Good. These are proposed practical thresholds. A failed gate can indicate a small, inconsistent or unresolved effect. Do not relax it after reading evaluation.
- Compare on held simulator bake groups for palette divergence, nominal agreement and sensitivity to measured scene changes. Store crop and transform definitions, source labels, geometry hashes and episode metadata before inference. Report distributions by bake and trajectory. Geometry-target comparisons are a secondary mechanistic check, with no width-supervised classifier. Report GPU memory, training time and warmed batch-64 inference where feasible. Initial proposed cap is two GPU-hours across the staged comparison, with a shape-only and timing check before launching any future fit.

## 1. Does a finer intermediate grid help before adding attention?

**Hypothesis.** Local evidence in infill is better preserved at stride 16 than after another 2 × 2 spatial reduction.

Compare a native-size pooled ResNet18 with two Layer3 spatial branches that receive the same intermediate tensor. Both branches use the same channel projection and shared per-location classifier/normalization. One consumes the 14 × 14 grid, while the other first applies fixed 2 × 2 average pooling to 7 × 7. Use a small nonlinear local block before mean pooling so the comparison can be sensitive to local information lost by downsampling. Keep an identical Layer4 global pathway in both spatial variants and match branch dimensions and active parameter counts. This makes the 7 versus 14 contrast a direct grid ablation. Interpret the baseline contrast separately because adding a branch changes representational capacity.

Test the common success gate on 14 vs 7 and inspect errors against both controls. If fine detail helps only on the synthetic slice, report a simulation-specific result. If the paired real gain is weak or accompanied by line or directed-risk harm, stop the resolution claim.

## 2. Does adaptive attention help at the same grid?

**Hypothesis.** Content-dependent token mixing helps distinguish deposition from neighboring infill after controlling spatial detail.

Compare one four-head self-attention block on the 14 × 14 projected Layer3 grid with a static cross-token MLP receiving the identical grid, positional encoding, pre-normalization, residual paths, channel FFN and readout. The position MLP shares its weights across feature channels. Use the same Layer4 global residual route, same input and same optimizer budget. Reuse Experiment 1's 14 × 14 non-mixing arm as a contextual control if its data, seed and schedule hashes match. Record trainable parameter counts, elapsed time and nominal error profiles.

The gate applies to attention minus the true spatial mixer. If both surpass the no-mixing branch similarly, the result supports spatial mixing without identifying value from adaptive attention. If attention fails the gate, retain the simpler head.

## 3. Do fine and coarse paths supply complementary evidence?

**Hypothesis.** Fine material boundaries and coarse deposited-track context improve discrimination together.

Proceed only if the earlier tests establish a spatial benefit or a prespecified simulation diagnostic shows a distinct fine-versus-coarse tradeoff worth testing. Compare fixed two-branch fusion of Layer3 14 × 14 and Layer4 7 × 7 against an equal-token-budget single-stage control with both scales derived from Layer3 (native and pooled). Use aligned channel projections, comparable active parameters, the successful mixing policy from Experiment 2, and identical branch aggregation. Treat a parameter-matched cross-scale attention arm as a conditional mechanistic contrast against ordinary fusion. Hold the pair of input branches and output width fixed in this contrast. Do not add Swin or a pretrained ViT backbone in this stage.

Use the shared primary gate and a simulation mechanistic safeguard. The multiscale model should preserve sensitivity to measured scene changes while reducing palette class flips or divergence relative to the matched control. Metric thresholds and eligible pairs should be frozen before execution. A small aggregate gain accompanied by increased appearance reliance or unresolved directed risk is insufficient for a multiscale claim.

## Proposed control paths

```mermaid
flowchart LR
  I["224 px RGB"] --> R["Shared pretrained ResNet18"]
  R --> F["Layer3 fine grid 14 × 14"]
  R --> C["Layer4 coarse grid 7 × 7"]
  F --> P["Fixed 2 × 2 pooling"]
  F --> L["Same local block on fine grid"]
  P --> Q["Same local block on pooled grid"]
  F --> A["Global attention at 14 × 14"]
  F --> S["Static token mixer at 14 × 14"]
  F --> M["Conditional two-scale fusion"]
  C --> M
```

In the first two experiments the Layer4 global vector is a shared residual input for every spatial variant. The diagram lists the tested contrasts and omits identical normalization, readout and residual operations.
