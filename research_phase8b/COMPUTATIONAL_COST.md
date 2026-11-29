# Computational cost

The execution host had an NVIDIA RTX PRO 4500 Blackwell with 32,623 MiB, approximately 31,547 MiB free before training, and roughly 748 GB free on the workspace drive. The initial 7-hour estimate was a conservative allocation inside the 24 GPU-hour soft budget. The smoke timings indicated a much shorter execution. Training used CUDA bfloat16 autocast, fused Adam, and channels-last model layout. Run time includes training and periodic validation and checkpoint writes. Concurrent fusion/efficiency execution overlaps some timings. The sum is a conservative pipeline-time aggregate and is not an isolated GPU utilization measurement.

| Arm | Trainable params | Head params | Head MAC | CNN convolution MAC | Smoke peak MiB | Training max MiB | Median training s | Warmed batch-64 forward ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M01 | 2,783,555 | 771 | 768 | 1,402,519,552 | 800.6 | 1167.9 | 5.10 | 4.37 |
| M02 | 2,950,595 | 167,811 | 2,687,360 | 1,402,519,552 | 809.3 | 1460.8 | 5.41 | 4.66 |
| M03 | 2,973,635 | 190,851 | 41,947,520 | 1,402,519,552 | 871.2 | 1235.5 | 5.59 | 4.74 |
| M04 | 2,950,723 | 167,939 | 2,638,208 | 1,402,519,552 | 812.9 | 1461.1 | 5.47 | 4.73 |
| M05 | 2,973,661 | 190,877 | 32,514,432 | 1,402,519,552 | 875.2 | 1238.0 | 5.62 | 4.80 |
| R18 | 11,178,051 | 1,539 | 1,536 | 1,813,561,344 | 947.0 | 1594.5 | 5.97 | 4.96 |
| F01 | 2,973,635 | 190,851 | 44,634,496 | 1,402,519,552 | 871.4 | 1235.4 | 14.50 | 5.05 |
| F02 | 2,973,661 | 190,877 | 35,127,680 | 1,402,519,552 | 875.1 | 1237.3 | 14.80 | 5.18 |

CNN MACs count convolution only. Head estimates count linear projections, static position mixing or attention products and FFN. Counting a multiply-accumulate as two operations yields approximate FLOPs of twice the combined MACs. Normalization, activations, pooling, optimizer and data transfers are excluded. Warmed inference uses random tensors and CUDA events, with no decoding or host transfer and possible concurrent GPU work. The fine heads widen spatial coverage and head cost. The full CNN has higher parameter count because it retains Layer4.

Completed **90 fits** for approximately **0.167 hours** of summed pipeline time. No model weights or input images appear in the share archive. Extended architecture-specific convergence fits, cross-scale attention, and extra simulation were outside the planned comparison.
