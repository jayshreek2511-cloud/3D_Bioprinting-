# Pretrained architecture comparison

The common 2,000 fit images are 1,000 real and 1,000 official synthetic, with each domain evenly split by line and infill. Draw order is matched within seed, and fixed image preprocessing emits 224 px ImageNet-normalized inputs. Mean results use three optimization seeds. The real 2,000-image cohort was previously opened in Phase 8B and all comparisons are exposed development evidence. It remains disjoint from selected training, validation and calibration file hashes.

| Horizon | Arm | Overall macro F1 | Line macro F1 | Infill macro F1 | Accuracy | Defective→Good | Good→defect |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 360 | R18 | 0.839 | 0.876 | 0.804 | 84.1% | 10.4% | 25.0% |
| 360 | M02 | 0.699 | 0.697 | 0.699 | 70.9% | 27.1% | 29.5% |
| 360 | Mobile | 0.897 | 0.947 | 0.847 | 89.7% | 7.4% | 15.3% |
| 360 | DeiT | 0.860 | 0.921 | 0.799 | 86.1% | 9.9% | 20.7% |
| 360 | Swin | 0.906 | 0.955 | 0.858 | 90.6% | 7.7% | 12.0% |
| 720 | R18 | 0.882 | 0.927 | 0.837 | 88.1% | 9.9% | 14.2% |
| 720 | M02 | 0.824 | 0.863 | 0.788 | 83.0% | 8.7% | 31.0% |
| 720 | Mobile | 0.901 | 0.944 | 0.860 | 90.2% | 5.6% | 17.4% |
| 720 | DeiT | 0.860 | 0.921 | 0.797 | 85.9% | 10.5% | 19.3% |
| 720 | Swin | 0.916 | 0.962 | 0.870 | 91.6% | 7.4% | 9.9% |
| 1440 | R18 | 0.888 | 0.930 | 0.847 | 88.8% | 8.7% | 15.1% |
| 1440 | M02 | 0.849 | 0.893 | 0.805 | 84.8% | 13.8% | 16.2% |
| 1440 | Mobile | 0.910 | 0.959 | 0.862 | 91.0% | 7.5% | 11.4% |
| 1440 | DeiT | 0.879 | 0.939 | 0.818 | 87.8% | 10.1% | 15.2% |
| 1440 | Swin | 0.902 | 0.942 | 0.862 | 90.1% | 7.4% | 13.5% |
| best | R18 | 0.887 | 0.927 | 0.848 | 88.7% | 8.8% | 14.9% |
| best | M02 | 0.854 | 0.899 | 0.809 | 85.3% | 12.4% | 17.1% |
| best | Mobile | 0.906 | 0.953 | 0.860 | 90.7% | 6.3% | 14.8% |
| best | DeiT | 0.878 | 0.940 | 0.817 | 87.8% | 10.2% | 15.2% |
| best | Swin | 0.917 | 0.964 | 0.870 | 91.6% | 7.1% | 10.2% |

## Paired contrasts at the validation-selected checkpoints

| Arm versus R18 | Slice | Seed 51 pp | Seed 52 pp | Seed 53 pp | Mean pp | 95% seed interval |
| --- | --- | --- | --- | --- | --- | --- |
| M02 | all | -3.26 | -2.67 | -4.09 | -3.34 | [-5.12, -1.55] |
| M02 | line | -3.02 | -1.52 | -3.93 | -2.82 | [-5.84, +0.20] |
| M02 | infill | -3.53 | -3.82 | -4.27 | -3.87 | [-4.81, -2.94] |
| Mobile | all | +0.29 | +3.17 | +2.25 | +1.90 | [-1.74, +5.55] |
| Mobile | line | -0.03 | +5.31 | +2.53 | +2.60 | [-4.02, +9.23] |
| Mobile | infill | +0.58 | +1.02 | +1.93 | +1.18 | [-0.55, +2.90] |
| DeiT | all | -0.42 | -0.77 | -1.42 | -0.87 | [-2.13, +0.39] |
| DeiT | line | +1.04 | +2.53 | +0.25 | +1.27 | [-1.60, +4.15] |
| DeiT | infill | -1.89 | -4.18 | -3.13 | -3.07 | [-5.91, -0.22] |
| Swin | all | +3.34 | +3.34 | +2.20 | +2.96 | [+1.32, +4.59] |
| Swin | line | +2.90 | +5.20 | +3.04 | +3.71 | [+0.52, +6.91] |
| Swin | infill | +3.76 | +1.48 | +1.34 | +2.19 | [-1.18, +5.57] |

Each interval is descriptive across three paired optimization seeds on this one image split. Checkpoint selection uses the separate validation set, so the difference can include different training durations. Paired matched-update effects at every horizon, the per-class confusion matrices, precision, recall and F1, and directed errors are retained in the machine-readable outputs. Run and augmentation parents are unresolved. The intervals do not establish independent printing-run performance.

[Per-checkpoint results and paired comparisons](results/study.json) · [Metrics ledger](results/cohort_metrics.csv)
