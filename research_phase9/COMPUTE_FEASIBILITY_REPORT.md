# Compute feasibility

The pre-fit pilot used NVIDIA RTX PRO 4500 Blackwell with 31.9 GiB VRAM and 30.5 GiB free, 63.3 GiB host RAM, 52.6 GiB free and 673.7 GiB free storage. PyTorch 2.11.0+cu128 used CUDA 12.8. The first pilot failed on an optimizer keyword and was corrected before fits.

The pilot decoded and hash-verified 1214 JPEG files/s. Contiguous upload measured 49766 images/s. Native uint8 arrays avoid repeated JPEG decode. Balanced prefixes are cached and placed in GPU memory. A full-catalogue array needs 67.4 GiB and exceeds free VRAM and RAM. The separate full stage uses disk-backed minibatches and incurs CPU/disk staging. Its pilot estimate is a lower bound.

| Budget | Updates | Decoded cache GiB | Pilot JPEG seconds | R18 three-seed GPU h | Mobile GPU h | Swin GPU h |
| --- | --- | --- | --- | --- | --- | --- |
| 4000 | 1440 | 0.561 | 3.296 | 0.020 | 0.036 | 0.099 |
| 10000 | 1440 | 1.402 | 8.239 | 0.020 | 0.036 | 0.099 |
| 25000 | 1440 | 3.505 | 20.597 | 0.020 | 0.036 | 0.099 |
| 50000 | 2160 | 7.010 | 41.195 | 0.029 | 0.053 | 0.148 |
| 100000 | 2160 | 14.019 | 82.389 | 0.029 | 0.053 | 0.148 |
| full | 7512 | 67.393 | 396.066 | 0.102 | 0.186 | 0.516 |

The source-study estimate was 0.395 GPU-hours. New completed fit pipelines sum to 1.278 wall-clock hours including validation and serialization. The soft allocation was 24 GPU-hours. Periodic snapshots record model, optimizer, RNGs, data order, elapsed time, accumulated loss and update. The resume path preserves the prior generation on stages started with the hardened runner. The exact continuation commands remain available.

[Resource pilot](results/compute_pilot.json) · [Forecast ledger](results/estimates.json) · [Resume commands](scripts/REPRODUCE.md)
