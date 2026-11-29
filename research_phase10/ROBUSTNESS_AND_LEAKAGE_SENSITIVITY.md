# Robustness and leakage sensitivity

The byte-SHA and decoded-pixel-SHA audit found zero overlaps between any audited fit roster and the protected validation, calibration and evaluation cohorts. The exact-duplicate sensitivity therefore retains the same evaluation images. For each budget all arms use the same retained evaluation IDs at dHash exclusion radii 3, 4 and 6. Radius zero denotes the full cohort. Perceptual proximity cannot establish a printing run or detect every transform. Sparse strata are withheld rather than used to claim stable ranks.

| Budget | Excluded dHash radius | Remaining | Line | Infill | R18 overall F1 | Mobile | Swin | Primary route form |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10000 | 0 | 2000 | 1000 | 1000 | 0.930 | 0.939 | 0.952 | 0.954 |
| 10000 | 3 | 1877 | 914 | 963 | 0.927 | 0.936 | 0.950 | 0.952 |
| 10000 | 4 | 1601 | 759 | 842 | 0.921 | 0.931 | 0.947 | 0.948 |
| 10000 | 6 | 868 | 347 | 521 | 0.899 | 0.912 | 0.936 | 0.933 |
| 50000 | 0 | 2000 | 1000 | 1000 | 0.941 | 0.965 | 0.970 | 0.971 |
| 50000 | 3 | 1497 | 690 | 807 | 0.933 | 0.958 | 0.963 | 0.965 |
| 50000 | 4 | 1113 | 471 | 642 | 0.920 | 0.949 | 0.955 | 0.959 |
| 50000 | 6 | 445 | 136 | 309 | 0.897 | 0.933 | 0.940 | 0.944 |
| 100000 | 0 | 2000 | 1000 | 1000 | 0.959 | 0.967 | 0.968 | 0.968 |
| 100000 | 3 | 1287 | 571 | 716 | 0.949 | 0.958 | 0.960 | 0.958 |
| 100000 | 4 | 881 | 351 | 530 | 0.940 | 0.950 | 0.949 | 0.948 |
| 100000 | 6 | 330 | 80 | 250 | 0.930 | 0.929 | 0.926 | 0.926 |
| full | 0 | 2000 | 1000 | 1000 | 0.976 | 0.987 | 0.990 | 0.989 |
| full | 3 | 849 | 413 | 436 | 0.976 | 0.984 | 0.986 | 0.986 |
| full | 4 | 508 | 215 | 293 | 0.962 | 0.981 | 0.983 | 0.983 |
| full | 6 | 153 | 37 | 116 | 0.939 | 0.973 | 0.967 | 0.967 |

| Full-data dHash radius | Pattern | Retained images | R18 F1 | Mobile F1 | Swin F1 | Primary cascade F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | line | 1000 | 0.990 | 0.995 | 0.994 | 0.993 |
| 0 | infill | 1000 | 0.963 | 0.979 | 0.985 | 0.985 |
| 3 | line | 413 | 0.997 | 0.997 | 0.994 | 0.994 |
| 3 | infill | 436 | 0.957 | 0.971 | 0.979 | 0.979 |
| 4 | line | 215 | 0.994 | 1.000 | 0.987 | 0.987 |
| 4 | infill | 293 | 0.940 | 0.967 | 0.980 | 0.980 |
| 6 | line | 37 | 0.944 | 1.000 | 0.944 | 0.944 |
| 6 | infill | 116 | 0.923 | 0.962 | 0.966 | 0.966 |

At full budget, the matched release check stores the primary one-sided classification bounds under every sufficiently populated mask. High-confidence nominal errors use scaled probability of at least 0.90.

| Budget | Seed | Arm | Pattern | Count of high-confidence errors |
| --- | --- | --- | --- | --- |
| 10000 | 51 | Mobile | infill | 19 |
| 10000 | 51 | Mobile | line | 5 |
| 10000 | 51 | Mobile/entropy/20/replace | infill | 35 |
| 10000 | 51 | Mobile/entropy/20/replace | line | 7 |
| 10000 | 51 | R18 | infill | 23 |
| 10000 | 51 | R18 | line | 7 |
| 10000 | 51 | R18/entropy/20/replace | infill | 39 |
| 10000 | 51 | R18/entropy/20/replace | line | 9 |
| 10000 | 51 | Swin | infill | 28 |
| 10000 | 51 | Swin | line | 4 |
| 10000 | 52 | Mobile | infill | 23 |
| 10000 | 52 | Mobile | line | 6 |
| 10000 | 52 | Mobile/entropy/20/replace | infill | 24 |
| 10000 | 52 | Mobile/entropy/20/replace | line | 9 |
| 10000 | 52 | R18 | infill | 24 |
| 10000 | 52 | R18 | line | 9 |
| 10000 | 52 | R18/entropy/20/replace | infill | 28 |
| 10000 | 52 | R18/entropy/20/replace | line | 15 |
| 10000 | 52 | Swin | infill | 12 |
| 10000 | 52 | Swin | line | 9 |
| 100000 | 51 | Mobile | infill | 15 |
| 100000 | 51 | Mobile | line | 5 |
| 100000 | 51 | Mobile/entropy/20/replace | infill | 19 |
| 100000 | 51 | Mobile/entropy/20/replace | line | 6 |
| 100000 | 51 | R18 | infill | 26 |
| 100000 | 51 | R18 | line | 7 |
| 100000 | 51 | R18/entropy/20/replace | infill | 24 |
| 100000 | 51 | R18/entropy/20/replace | line | 9 |
| 100000 | 51 | Swin | infill | 18 |
| 100000 | 51 | Swin | line | 6 |
| 100000 | 52 | Mobile | infill | 25 |
| 100000 | 52 | Mobile | line | 4 |
| 100000 | 52 | Mobile/entropy/20/replace | infill | 11 |
| 100000 | 52 | Mobile/entropy/20/replace | line | 7 |
| 100000 | 52 | R18 | infill | 17 |
| 100000 | 52 | R18 | line | 9 |
| 100000 | 52 | R18/entropy/20/replace | infill | 13 |
| 100000 | 52 | R18/entropy/20/replace | line | 10 |
| 100000 | 52 | Swin | infill | 7 |
| 100000 | 52 | Swin | line | 7 |
| 50000 | 51 | Mobile | infill | 22 |
| 50000 | 51 | Mobile | line | 6 |
| 50000 | 51 | Mobile/entropy/20/replace | infill | 14 |
| 50000 | 51 | Mobile/entropy/20/replace | line | 5 |
| 50000 | 51 | R18 | infill | 12 |
| 50000 | 51 | R18 | line | 7 |
| 50000 | 51 | R18/entropy/20/replace | infill | 17 |
| 50000 | 51 | R18/entropy/20/replace | line | 8 |
| 50000 | 51 | Swin | infill | 13 |
| 50000 | 51 | Swin | line | 5 |
| 50000 | 52 | Mobile | infill | 18 |
| 50000 | 52 | Mobile | line | 9 |
| 50000 | 52 | Mobile/entropy/20/replace | infill | 16 |
| 50000 | 52 | Mobile/entropy/20/replace | line | 9 |
| 50000 | 52 | R18 | infill | 16 |
| 50000 | 52 | R18 | line | 8 |
| 50000 | 52 | R18/entropy/20/replace | infill | 17 |
| 50000 | 52 | R18/entropy/20/replace | line | 8 |
| 50000 | 52 | Swin | infill | 14 |
| 50000 | 52 | Swin | line | 6 |
| full | 51 | Mobile | infill | 7 |
| full | 51 | Mobile | line | 3 |
| full | 51 | Mobile/entropy/20/replace | infill | 5 |
| full | 51 | Mobile/entropy/20/replace | line | 3 |
| full | 51 | R18 | infill | 12 |
| full | 51 | R18 | line | 5 |
| full | 51 | R18/entropy/20/replace | infill | 5 |
| full | 51 | R18/entropy/20/replace | line | 4 |
| full | 51 | Swin | infill | 5 |
| full | 51 | Swin | line | 3 |
| full | 52 | Mobile | infill | 7 |
| full | 52 | Mobile | line | 2 |
| full | 52 | Mobile/entropy/20/replace | infill | 10 |
| full | 52 | Mobile/entropy/20/replace | line | 3 |
| full | 52 | R18 | infill | 9 |
| full | 52 | R18 | line | 9 |
| full | 52 | R18/entropy/20/replace | infill | 12 |
| full | 52 | R18/entropy/20/replace | line | 6 |
| full | 52 | Swin | infill | 10 |
| full | 52 | Swin | line | 3 |

The 107 matched Blender states come from 19 held bakes and use base, palette and zoom views. Palette preserves projection. Zoom changes projection. Report agreement with the nominal simulation command alongside class flips and divergence. No simulation outcome validates physical deposition quality.

| Budget | Arm | Pattern | View | Pairs | Class flips | JS | Base nominal agreement | View agreement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100000 | R18 | line | held_palette | 112 | 16.1% | 0.046 | 39.3% | 39.3% |
| 100000 | R18 | line | zoom | 112 | 39.3% | 0.087 | 39.3% | 64.3% |
| 100000 | R18 | infill | held_palette | 102 | 17.6% | 0.039 | 36.3% | 36.3% |
| 100000 | R18 | infill | zoom | 102 | 34.3% | 0.116 | 36.3% | 60.8% |
| 100000 | Mobile | line | held_palette | 112 | 9.8% | 0.048 | 38.4% | 39.3% |
| 100000 | Mobile | line | zoom | 112 | 22.3% | 0.067 | 38.4% | 37.5% |
| 100000 | Mobile | infill | held_palette | 102 | 14.7% | 0.057 | 36.3% | 35.3% |
| 100000 | Mobile | infill | zoom | 102 | 13.7% | 0.049 | 36.3% | 45.1% |
| 100000 | Swin | line | held_palette | 112 | 8.0% | 0.021 | 34.8% | 38.4% |
| 100000 | Swin | line | zoom | 112 | 12.5% | 0.035 | 34.8% | 40.2% |
| 100000 | Swin | infill | held_palette | 102 | 18.6% | 0.065 | 56.9% | 49.0% |
| 100000 | Swin | infill | zoom | 102 | 14.7% | 0.042 | 56.9% | 63.7% |
| 100000 | cascade | line | held_palette | 112 | 8.0% | 0.022 | 34.8% | 38.4% |
| 100000 | cascade | line | zoom | 112 | 12.5% | 0.037 | 34.8% | 40.2% |
| 100000 | cascade | infill | held_palette | 102 | 19.6% | 0.067 | 56.9% | 49.0% |
| 100000 | cascade | infill | zoom | 102 | 14.7% | 0.056 | 56.9% | 63.7% |
| full | R18 | line | held_palette | 112 | 9.8% | 0.040 | 38.4% | 39.3% |
| full | R18 | line | zoom | 112 | 31.2% | 0.067 | 38.4% | 62.5% |
| full | R18 | infill | held_palette | 102 | 13.7% | 0.025 | 36.3% | 35.3% |
| full | R18 | infill | zoom | 102 | 29.4% | 0.084 | 36.3% | 64.7% |
| full | Mobile | line | held_palette | 112 | 13.4% | 0.025 | 37.5% | 39.3% |
| full | Mobile | line | zoom | 112 | 25.9% | 0.086 | 37.5% | 34.8% |
| full | Mobile | infill | held_palette | 102 | 11.8% | 0.039 | 35.3% | 35.3% |
| full | Mobile | infill | zoom | 102 | 18.6% | 0.069 | 35.3% | 50.0% |
| full | Swin | line | held_palette | 112 | 25.0% | 0.046 | 42.0% | 39.3% |
| full | Swin | line | zoom | 112 | 15.2% | 0.047 | 42.0% | 49.1% |
| full | Swin | infill | held_palette | 102 | 29.4% | 0.102 | 65.7% | 39.2% |
| full | Swin | infill | zoom | 102 | 14.7% | 0.034 | 65.7% | 66.7% |
| full | cascade | line | held_palette | 112 | 25.0% | 0.068 | 42.0% | 39.3% |
| full | cascade | line | zoom | 112 | 15.2% | 0.047 | 42.0% | 49.1% |
| full | cascade | infill | held_palette | 102 | 28.4% | 0.101 | 63.7% | 39.2% |
| full | cascade | infill | zoom | 102 | 16.7% | 0.052 | 63.7% | 66.7% |

[Exact overlap audit](results/exact_overlap_audit.json) · [Common hash masks](manifests/perceptual_masks.csv) · [Held state and bake pairs](results/simulator_pairs.csv)
