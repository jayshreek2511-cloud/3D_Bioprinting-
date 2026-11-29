# Spatial tokenization audit

Lightweight forward passes exercised the original implementations, including unchanged heads at an actual 224 × 224 input. Shapes are channels × height × width unless designated tokens × embedding. Each row describes the single-image case.

| Path | Stage | Archived input | 224 px input |
| --- | --- | --- | --- |
| B04 | Conv block1 + max pool | 32 × 64 × 64 | 32 × 112 × 112 |
| B04 | Conv block2 + max pool | 48 × 32 × 32 | 48 × 56 × 56 |
| B04 | Conv block3 + max pool | 64 × 16 × 16 | 64 × 28 × 28 |
| B04 | Extra average pool | 64 × 8 × 8 | 64 × 14 × 14 |
| B04 | Spatial sequence | 64 × 64 | 196 × 64, rejected by the fixed 64-position table |
| ResNet18 | Conv1 + BN and ReLU | 64 × 64 × 64 | 64 × 112 × 112 |
| ResNet18 | Max pool and layer1 | 64 × 32 × 32 | 64 × 56 × 56 |
| ResNet18 | Layer2 | 128 × 16 × 16 | 128 × 28 × 28 |
| ResNet18 | Layer3 | 256 × 8 × 8 | 256 × 14 × 14 |
| ResNet18 | Layer4 | 512 × 4 × 4 | 512 × 7 × 7 |
| H02 | Layer4 flattened then 512→128 projection | 16 × 128 | 49 × 128, rejected by the fixed 16-position table |
| H01/H03/B02/B06 | Layer4 globally averaged | 512 values | 512 values |
| B03 DINOv2 | Stride-14 patch stem, then add CLS | 81 + 1 tokens at 126 px | 256 + 1 tokens |
| B03 DINOv2 | 12 Transformer blocks and final normalization | 82 × 384, read CLS | 257 × 384, read CLS |

![Verified architecture paths](figures/architecture_paths.png)

The B04 convolutions, three max pools and extra average pool precede tokenization. The effective sampling stride is 16 pixels. The H02 final grid has stride 32. H02 flattens spatially before attention and averages afterwards. The source also computes a separate pooled vector used by auxiliaries, but the H02 classifier receives the unpooled path. H03 globally averages before its channel MLP. Learned absolute positions distinguish spatial sites in B04 and H02. Neither head merges layers at different resolutions. Positional embeddings cannot recover spatial information removed by downsampling. A coarse CNN feature may retain fine evidence in channels, so tensor size alone cannot establish that relevant boundaries are invisible.

DINOv2 interpolates learned positions from its native pretraining grid, includes CLS during attention and exports only the final normalized CLS to the frozen linear-probe cache. The probe had no direct spatial readout. The 224 shape check establishes compatibility and gives no 224 accuracy evidence. The two hybrid heads require a new position strategy and matched training for native-size claims.

| Attention path | N, d, blocks | QK + AV MAC/image | Attention projections + FFN + QK/AV MAC/image | Score cells per head per layer |
| --- | --- | --- | --- | --- |
| B04 at 128 | 64, 64, 2 | 1.05M | 5.24M | 4,096 |
| B04 at 224 with hypothetical compatible positions | 196, 64, 2 | 9.83M | 22.68M | 38,416 |
| H02 at 128 | 16, 128, 1 | 0.066M | 2.16M | 256 |
| H02 at 224 with hypothetical compatible positions | 49, 128, 1 | 0.615M | 7.04M | 2,401 |
| B03 at 126 including CLS | 82, 384, 12 | 0.062G | 1.803G | 6,724 |
| B03 at 224 including CLS | 257, 384, 12 | 0.609G | 6.067G | 66,049 |

These estimates use 2N²d for query–key and attention–value products and add 4Nd² and 2Ndd_ff per block. They exclude the stem, token projection, normalization, elementwise operations and classifier. Actual GPU memory and time depend on kernels and batching. DINOv2's 12 blocks and width dominate cost even with its archived 82-token sequence.

[Forward-pass shapes and expected failure messages](results/tensor_shapes.csv) · [Audit script](scripts/audit.py)
