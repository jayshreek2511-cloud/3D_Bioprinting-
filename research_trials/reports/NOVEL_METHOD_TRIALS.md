# Novel-method trials

All main comparisons share a small CNN encoder, 251 fit and 148 held geometry states, two views per state, 96 optimizer updates, fixed seed slots 42–44, and the same synthetic checkpoint criterion. Classification-only replicates its base image to match view count. Ordinary augmentation applies one flip/color-jitter view. Controlled variants use the recorded rendered liquid-color change. The paired condition also penalizes same-geometry cosine distance. No real imagery enters optimization or checkpoint selection in these trials. Real metrics below are provisional transfer screens.

## Geometry, ordinal and pattern heads

| Main run | Held synthetic base macro F1 | Held palette macro F1 | Provisional real macro F1 | Line-width ridge probe MAE (mask px) |
|---|---:|---:|---:|---:|
| Classification only | 0.355 | 0.232 | 0.275 | 1.220 |
| Eligible width auxiliary | 0.399 | 0.142 | 0.276 | 0.916 |
| Pattern-specific geometry auxiliaries | 0.321 | 0.142 | 0.274 | 1.146 |
| Projected liquid mask auxiliary | 0.442 | 0.145 | 0.292 | 0.985 |
| Ordinal cumulative classification | 0.426 | 0.142 | 0.282 | 1.171 |
| Pattern embedding | 0.469 | 0.142 | 0.297 | 1.048 |
| Pattern-specific output heads | 0.402 | 0.209 | 0.329 | 0.693 |

The projected-mask head achieved 0.917 mean IoU on the held 16 × 16 projected target. It improved held base F1 and width-probe error versus the classification-only run, with lower held-palette F1 and weak real transfer. Width supervision reduced the width-probe error. The joint width/coverage treatment reduced held-base class F1. Coverage probes use continuous central projected coverage. No regression target is applied where its geometry is ineligible. The mask score is for the projected target, with no real segmentation labels.

The ordinal loss encodes Under→Good→Over as nominal commanded amount. Steady F1 rose from 0.369 to 0.477, and post-step F1 moved from 0.307 to 0.293. Ordinal loss does not represent defect severity. Pattern was supplied from the source metadata at inference. The conditioned model increased held steady F1, while held post-step F1 was lower than pooled. The two-head real result is descriptive and remains low in absolute terms.

## Paired representation experiment

Without class-balance resampling, controlled augmentation and controlled-plus-consistency predicted Over for every held base case at the selected checkpoints in all three seeds. Both had near-zero appearance and extreme-scale cosine distances. Similarity alone therefore gave a misleading invariance signal. Mean embedding standard deviation was approximately 0.003, and width-probe MAE rose to about 2.68 px.

A targeted second comparison balanced draws by nominal class on the same state pool with identical image counts, policies and 96 optimizer updates per run. Replacement sampling changes the frequency of repeated states. This was a single sampling diagnostic across the four treatments, with no hyperparameter search.

| Class-balanced treatment | Held base F1 | Held palette F1 | Provisional real F1 | Appearance distance | Extreme-scale distance |
|---|---:|---:|---:|---:|---:|
| Repeated base | 0.483 | 0.154 | 0.303 | 0.436 | 0.330 |
| Ordinary augmentation | 0.475 | 0.142 | 0.280 | 0.442 | 0.410 |
| Controlled color | 0.412 | 0.179 | 0.288 | 0.206 | 0.210 |
| Controlled color + consistency | 0.389 | 0.252 | 0.202 | ~0.000 | 0.094 |

Balanced sampling removed the exact majority-only pattern from the controlled screen, but the paired objective still shrank geometry separation and penalized the real check. The held palette improves when paired consistency is added, with clear tradeoffs. The result does not establish transferable disentanglement. The experimental comparison should be replicated with state diversity that changes camera, path and coverage independently, and objective validation that tracks geometry as well as appearance.

G5 remains postponed. The transition and Cryptomatte experiments support spatial projection and visibility checks. They supply no validated time-of-deposition target or independent real inference metadata for history-aware tokens.
