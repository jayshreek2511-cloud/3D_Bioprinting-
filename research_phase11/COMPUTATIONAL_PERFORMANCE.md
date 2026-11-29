# Computational performance

The timing trials are the frozen Phase 10 full-training standalone records for these exact seed-51 checkpoints. The two 120-image panels are class/pattern balanced and a natural real-share proxy. The protocol warms each model, randomizes image and model order, and repeats three times. Batch-1 BF16 latency includes JPEG decode, normalization, transfer, model inference, synchronized CPU probability transfer and final label processing. The panels use exposed development images and do not consume the reserved test.

| Model | Panel | Trials | Parameters | Profiled MACs | Peak allocated MiB | Mean ms | Median ms | P95 ms | P99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Swin-Tiny (51) | balanced | 360 | 27,521,661 | 4,489,800,960 | 127.82 | 12.207 | 12.074 | 13.288 | 14.242 |
| Swin-Tiny (51) | natural_proxy | 360 | 27,521,661 | 4,489,800,960 | 127.82 | 12.223 | 12.087 | 13.474 | 14.811 |
| ResNet18 (51) | balanced | 360 | 11,178,051 | 1,813,562,880 | 60.80 | 3.321 | 3.237 | 3.758 | 4.474 |
| ResNet18 (51) | natural_proxy | 360 | 11,178,051 | 1,813,562,880 | 60.80 | 3.278 | 3.234 | 3.673 | 4.025 |
| MobileNetV3-Large (51) | balanced | 360 | 4,205,875 | 215,313,600 | 28.79 | 7.718 | 7.546 | 8.579 | 10.239 |
| MobileNetV3-Large (51) | natural_proxy | 360 | 4,205,875 | 215,313,600 | 28.79 | 7.720 | 7.603 | 8.482 | 9.054 |

The timing host used NVIDIA RTX PRO 4500 Blackwell, Intel64 Family 6 Model 173 Stepping 1, GenuineIntel, Windows-11-10.0.26200-SP0, CUDA 12.8 and PyTorch 2.11.0+cu128. The supplementary footprint pass used one resident model and a warm batch of one. Peak allocation includes model storage and execution, minus the common pre-model CUDA allocations. MACs count each convolution module once using its output size, kernel and channel groups, plus half of the profiled leaf GEMM FLOPs for linear layers and attention. This avoids counting nested convolution events twice. Elementwise, normalization, reduction and uninstrumented fused operators are outside that convention. These measurements characterize the workstation. Phase 10 remains the record for the rejected cascade's mean and tail latency comparison.

[Timing samples](results/frozen_phase10_standalone_timing.csv.gz) · [Profiler and hardware ledger](results/computational.json)
