# Matched CNN–Transformer comparison

H01, H02 and H03 start from the same pretrained ResNet18 feature extractor and fine-tune it. All use the same 6,000 official-train fit pool, normalized 128 px images, 360 updates of 64 images, corresponding update-level paired draws, and three seeds. The displayed inference times are benchmarked separately from model selection. H02 uses 16 feature-grid tokens with learned position and one 4-head block. H03 uses a two-layer residual MLP. H01 uses global pooling and a linear classifier. Nozzle-relative attention is pending genuine landmarks.

| Head | Active head parameters | Provisional real macro F1 | Good→Over | Defective→Good |
|---|---:|---:|---:|---:|
| H01 global pooling | 1,539 | 0.911 | 0.122 | 0.056 |
| H02 Transformer | 200,579 | 0.913 | 0.108 | 0.061 |
| H03 matched non-attention | 197,763 | 0.908 | 0.093 | 0.057 |

The attention–pooling difference was about +0.002 on average with mixed directions across paired seeds. The attention–MLP contrast also varied across seeds. Attention used a head roughly 130 times the size of pooling. The non-attention control had the lowest Good→Over error in this run, while pooling had the lowest defective→Good rate. The three mean F1 values do not establish a robust attention advantage on provisional images, and the independent real-run question remains open. See the paired deltas and recorded inference benchmark.

A warmed FP16 CUDA-event benchmark with fixed 64-image tensors returned median forward times of 2.52, 2.83, and 2.34 ms per batch for H01, H02 and H03. These exclude image decoding and host transfer. Hardware and scheduling affect exact timings.

