# Phase 14 final report

## Research questions

1. How sensitive is the frozen extrusion classifier to exact and perceptual similarity, and can physical-run independence be established?
2. Can inference cost be reduced while preserving predictive performance on development data?

## Frozen study and reproducibility

The Phase 11 primary is Swin-Tiny seed 51, update 7,512. Its checkpoint SHA-256 matched the frozen lock. Replaying saved official predictions on 122,380 images gave 95.375% accuracy and 95.240% macro F1. The fit roster contains 480,725 images. Phase 10 validation, calibration and exposed development evaluation are separate from the official test. New pilots use development or fit data only. The official predictions were reused for prespecified retrospective sensitivity analysis.

The environment was Windows, Python 3.12.10, PyTorch 2.11.0+cu128 and an NVIDIA RTX PRO 4500 Blackwell with approximately 31.86 GiB GPU memory. Disk and Git status are recorded in [environment](environment.json). All new outputs are under this directory. No Git push was performed.

## Completed experiments

### Similarity and independence

Stored byte and decoded hashes showed zero exact fit-to-test matches and 25 duplicate excess rows within the test. Prespecified dHash distance thresholds retained 36,944, 22,686 and 6,839 images at distances greater than 3, 4 and 6. Macro F1 was 94.476%, 94.084% and 93.540% respectively. The exact-filtered result was 95.235%.

The strict subset changes the image composition. Its lower score cannot establish how much leakage caused the original score. Image-level bootstrap intervals assume independent images. A sampled development nearest-neighbor analysis compared 256 queries against 2,048 fit examples using dHash, pooled MobileNet and pooled Swin features. It found three Swin errors. Proxy connected-component bootstrap was also tested on those queries. These groups lack verified physical-run meaning.

[Detailed findings](limitation4/LIMITATION4_FINDINGS.md) · [Metrics](limitation4/perceptual_metrics.csv) · [Class and stratum results](limitation4/class_and_stratum_metrics.json) · [Figure](limitation4/similarity_sensitivity.png)

### Efficiency

Three frozen models were benchmarked in FP32, BF16 and FP16 on a fixed 120-image development panel. At FP32, Swin achieved 100% macro F1 and 9.51 ms mean latency, MobileNet 99.13% and 4.53 ms, and ResNet18 97.46% and 1.77 ms. These are model-forward timings on resident inputs. P95, P99, throughput, serialized size, memory and per-class metrics are in the [benchmark table](limitation5/benchmark.csv).

A two-seed, 50-update distillation pilot produced development macro F1 changes of 57.72% to 52.11% and 48.67% to 52.21%. The direction was inconsistent. The historical cascade reduced mean latency from 12.207 to 5.237 ms on the balanced timing panel, while P95 rose from 13.288 to 14.955 ms. It failed the 110% P95 gate.

[Detailed findings](limitation5/LIMITATION5_FINDINGS.md) · [Accuracy–latency figure](limitation5/accuracy_latency.png) · [Distillation results](limitation5/distillation_pilot.csv) · [Cascade timing](limitation5/historical_cascade_tails.csv)

## Failed experiments

Dynamic INT8 of all Swin linear layers failed in the attention implementation. The initial ResNet state-dict load failed and was corrected before benchmarking. torch.compile failed due to missing working Triton. ONNX export failed due to missing onnx. [Failure details](limitation5/optimized_probes.json)

## Not executed

Physical-run-disjoint retraining, static quantization, TensorRT inference and a newly selected cascade were not executed. Physical-run metadata and required optimized backends were unavailable. No independent printing-run evaluation can be inferred from proxy groups.

## Insufficient evidence and supported conclusions

The frozen image-level sensitivity results reproduce the prior study. The small development benchmark suggests faster CNN alternatives on this GPU. The distillation pilot and limited sample do not establish a general improvement. The original cascade still fails the tail-latency gate.

## Future work

Obtain verified acquisition identifiers and independent physical runs for grouped evaluation. Repeat efficiency comparisons on larger predefined development panels and target hardware. Evaluate supported quantization backends and longer matched distillation runs before considering deployment. Keep the official test frozen.

## Reproduction

From the project root, run the scripts in order with Python 3.12, NumPy, PyTorch, torchvision, Pillow and matplotlib. They require the original local Phase 9–11 manifests, checkpoints and extracted source images. Scripts write only Phase 14 outputs. GPU timing requires an available CUDA device.

```powershell
python -B research_phase14/scripts/audit.py
python -B research_phase14/scripts/neighbors.py
python -B research_phase14/scripts/cnn_neighbors.py
python -B research_phase14/scripts/lineage_groups.py
python -B research_phase14/scripts/benchmark.py
python -B research_phase14/scripts/distill.py
python -B research_phase14/scripts/optimized.py
python -B research_phase14/scripts/summarize.py
```

The benchmark can resume from an existing benchmark CSV. Timing results vary by device and load. The distillation pilot retains numerical results and commands for rerunning it. No new model checkpoints are included in the share archive.
