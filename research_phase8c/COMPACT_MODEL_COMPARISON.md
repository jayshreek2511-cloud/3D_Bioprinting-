# Compact-model comparison

MobileNetV3-Large, DeiT-Tiny and M02 share the image budget and target. Their parameter, MAC and latency rankings need not agree. Retain R18 and Swin in the table to anchor scale and compute. The accuracy endpoints use validation-selected checkpoints.

| Arm | Overall F1 | Infill F1 | Trainable params | Approx. MACs/image | Max allocated MiB | Median full fit s | GPU b1 ms | E2E b1 ms | GPU b64 ms | E2E b64 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R18 | 0.887 | 0.848 | 11,178,051 | 1,813,562,880 | 1357 | 40.8 | 2.17 | 3.20 | 5.09 | 41.08 |
| M02 | 0.854 | 0.809 | 2,950,595 | 1,405,206,912 | 1175 | 21.0 | 2.26 | 3.42 | 4.74 | 41.09 |
| Mobile | 0.906 | 0.860 | 4,205,875 | 215,313,600 | 1847 | 39.8 | 7.00 | 7.97 | 6.58 | 43.25 |
| DeiT | 0.878 | 0.817 | 5,524,995 | 1,253,491,776 | 1579 | 46.4 | 4.80 | 6.07 | 5.95 | 42.71 |
| Swin | 0.917 | 0.870 | 27,521,661 | 4,489,800,960 | 5084 | 123.2 | 11.05 | 12.43 | 28.63 | 65.43 |

MAC counts include convolutions, linear layers and estimated attention products. They exclude nonlinearities, normalization, pooling, preprocessing and some tensor movement. GPU times are median CUDA-event forward measurements on warmed, preprocessed CUDA tensors after 12 warm-ups. End-to-end times include local JPEG decoding, native-shape validation, RGB normalization, transfer, forward and copying logits to host. They exclude acquisition and scheduling and apply to this workstation. Fit time includes validation and checkpoint writes and the duration selected for extension where applicable. The archived peak training allocator values include resident data. The benchmark JSON also records incremental allocation above the warmed forward baseline for batches 1 and 64.

| Arm versus Mobile | Slice | Seed 51 pp | Seed 52 pp | Seed 53 pp | Mean pp | 95% seed interval |
| --- | --- | --- | --- | --- | --- | --- |
| DeiT | all | -0.72 | -3.94 | -3.67 | -2.77 | [-7.22, +1.67] |
| DeiT | line | +1.07 | -2.78 | -2.28 | -1.33 | [-6.53, +3.87] |
| DeiT | infill | -2.47 | -5.19 | -5.07 | -4.24 | [-8.07, -0.42] |
| M02 | all | -3.55 | -5.83 | -6.34 | -5.24 | [-8.93, -1.55] |
| M02 | line | -2.99 | -6.83 | -6.45 | -5.42 | [-10.68, -0.16] |
| M02 | infill | -4.10 | -4.84 | -6.21 | -5.05 | [-7.70, -2.39] |

A compressive choice requires a practical latency or storage constraint and a tolerance for F1 and defect-acceptance deltas. The compact models have fewer parameters than R18. Their compute profiles should be interpreted using measured latency and memory alongside that fact. No deployment hardware or predictive-safety claim follows from the timing.

[Accuracy versus latency](figures/compute_tradeoff.png) · [Raw benchmark summaries](results/benchmark.json)
