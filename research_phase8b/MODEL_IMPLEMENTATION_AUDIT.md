# Model implementation audit

All arms start from the checksum-verified torchvision ImageNet ResNet18. The controlled CNN stem through Layer3 outputs B × 256 × 14 × 14 on 224 px RGB. R18 additionally runs Layer4, producing B × 512 × 7 × 7. The controlled global pooled reference M01 has a 256→3 readout. M02 and M04 derive 16 tokens from adaptive average pooling of the Layer3 map to 4 × 4. M03 and M05 preserve its 196 native tokens. There is no fine-grid upsampling. For spatial heads, row-major flattening is followed by 256→128 projection and a learned absolute position table, pre-LayerNorm, a token mixer, residual dropout, shared-design 128→256→128 GELU FFN, token mean and a 128→3 classifier.

| Model | Grid | Mixer input and output | Cross-position operation |
| --- | --- | --- | --- |
| M01 | Native then pooled | B × 256 | Global mean without a learned spatial mixer |
| M02 | 4 × 4 | B × 16 × 128 | Four-head content-dependent attention |
| M03 | 14 × 14 | B × 196 × 128 | Four-head content-dependent attention |
| M04 | 4 × 4 | B × 16 × 128 | Four learned separable row/column maps shared across input images |
| M05 | 14 × 14 | B × 196 × 128 | Four learned separable row/column maps shared across input images |
| R18 | 7 × 7 Layer4 then pooled | B × 512 | Full standard CNN reference |
| F01/F02 | Dual grid with shared head | B × 16 × 128 and B × 196 × 128 | Attention/static respectively, average both summaries before a common readout |

Each static branch uses fixed learned position mixing and a separate position-wise channel MLP to match active capacity. Separable mixing and the extra pointwise block are residual functional differences. Attention also uses internal probability dropout. All spatial arms use the same external residual dropout and FFN dropout settings. Within a grid, the common head portions are initialized identically at a given seed. Fine versus coarse changes the number of learned positions and both token count and mixing span. Both derive from the same spatial CNN map.

Smoke tests checked row-major token order, learned-position tensor dimensions and gradient presence, attention shape B × 4 × N × N, downstream sensitivity to a perturbation at an earlier token for the static mixers, finite forward/backward and active stem gradients, shared pretrained stem fingerprint, checkpoint round-trip and reproducible draw manifests. During training the lock verified equal draw hashes across arms for each pool, budget and optimizer seed. The two matched same-grid head parameter differences were 128 and 26. Counts, time and compute are in the computational report.

[Architecture paths](figures/architecture_paths.png) · [Training and smoke code](scripts/train.py)
