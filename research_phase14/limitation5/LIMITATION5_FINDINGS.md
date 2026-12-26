# Limitation 5 findings

## Development benchmark

The fixed 120-image exposed real development panel uses seed 1402. Frozen seed-51 Swin, MobileNetV3-Large and ResNet18 were loaded with their recorded checksums. Each mode used the same images, batch size 1 for timing, 20 warm-up forwards and 3 repetitions. CUDA synchronization surrounds each forward. Accuracy uses batch 16. FP32, BF16 and FP16 were measured on the same GPU with four CPU threads and channels-last model storage. Timing excludes image decoding and transfer. Peak CUDA allocator figures include resident model and inputs and are not isolated model-only memory.

[Benchmark results](benchmark.csv) · [Timing samples](.) · [Environment](benchmark_environment.json) · [Accuracy–latency plot](accuracy_latency.png)

Swin FP32 reached 100% macro F1 on this small panel at 9.51 ms mean and 10.56 ms P95. Mobile FP32 reached 99.13% at 4.53 ms mean and 5.08 ms P95. ResNet18 FP32 reached 97.46% at 1.77 ms mean and 3.29 ms P95. Swin BF16 and FP16 preserved class decisions on this panel, with mean latencies of 11.21 and 11.44 ms. These results are conditional on this panel and hardware. They do not establish equivalence on the full cohort.

Dynamic INT8 on all Swin linear layers failed because the attention implementation expected a tensor weight. The recorded error is in [failures](failures.json). Static quantization was not executed. torch.compile failed because a working Triton installation was unavailable. ONNX export failed because the onnx package was missing. TensorRT was unavailable. [Probe details](optimized_probes.json)

## Distillation pilot

Two seeds, 141 and 142, compared ImageNet-initialized MobileNetV3-Large with hard-label training and a 0.5-weighted temperature-2 distillation loss. Both arms used the same 512 fit images, initialization, sampled batch order, 50 AdamW updates and batch size 16. The frozen Swin teacher generated targets on fit images only. Validation and development IDs were disjoint from fit. The teacher had trained on the fit roster, so these targets provide training supervision. No official test was used.

Development macro F1 for supervised versus distilled was 57.72% versus 52.11% at seed 141 and 48.67% versus 52.21% at seed 142. The direction differed across seeds. This short pilot does not support a general benefit. [Seed results](distillation_pilot.csv) · [Protocol](distillation_protocol.json)

## Cascade tail latency

The archived Phase 10 timing trials were reanalysed without changing the router. On the balanced panel, the cascade averaged 5.237 ms versus Swin 12.207 ms. P95 was 14.955 ms versus 13.288 ms, exceeding the 110% bound. Routed requests were 16.7% and averaged 14.803 ms. Local requests averaged 3.324 ms. Sequential CNN and Swin execution explains the slower routed population. The archived timings do not isolate copying, synchronization and router overhead individually. The natural-proxy panel routed 33.3% and had P95 15.274 ms. [Timing breakdown](historical_cascade_tails.csv)

## Execution limitations

The benchmark is a development pilot, with one panel and a single GPU. The first ResNet loading attempt failed on state-dict names and was corrected by mapping the archived wrapper keys to torchvision names. The initial benchmark had already saved Swin and Mobile results before that failure. New optimized engines require their missing dependencies and separate validation. No new checkpoint was retained.
