# Real-only versus mixed-source training

Compare Mobile and Swin with the same seed, 2160 matched updates and separate validation-selected checkpoints. The 50K real-only roster matches the preserved 50K Phase 9 balanced roster's pattern/class counts. The natural eligible pool cannot supply 16,666 unique real images in every 100K stratum. At 100K the study caps strata by unique supply and redistributes unused slots. The matched companion contains 50,000 real and 50,000 official synthetic images with **identical pattern/class counts** to that skew-constrained real-only roster. The original Phase 9 balanced 100K results provide a separate unmatched reference. Real-only 50K is nested within real-only 100K.

| Nominal stratum | 50K count | 100K matched count | 100K archived balanced count |
| --- | --- | --- | --- |
| infill/good | 8334 | 19139 | 16667 |
| infill/over | 8334 | 19139 | 16667 |
| infill/under | 8333 | 19138 | 16667 |
| line/good | 8333 | 19138 | 16667 |
| line/over | 8333 | 11986 | 16666 |
| line/under | 8333 | 11460 | 16666 |

| Model | Count/horizon | Slice | Real-only F1 | Matched mixed F1 | Seed 51 pp | Seed 52 pp | Mean pp | Descriptive seed interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mobile | 50000/matched | all | 0.970 | 0.964 | +0.03 | +1.05 | +0.54 | [-5.95, +7.03] |
| Mobile | 50000/matched | line | 0.989 | 0.985 | -0.20 | +1.11 | +0.46 | [-7.89, +8.80] |
| Mobile | 50000/matched | infill | 0.950 | 0.944 | +0.24 | +0.98 | +0.61 | [-4.08, +5.30] |
| Mobile | 50000/selected | all | 0.974 | 0.964 | +0.95 | +1.20 | +1.08 | [-0.55, +2.70] |
| Mobile | 50000/selected | line | 0.991 | 0.987 | +0.10 | +0.61 | +0.35 | [-2.84, +3.55] |
| Mobile | 50000/selected | infill | 0.957 | 0.940 | +1.78 | +1.79 | +1.79 | [+1.70, +1.87] |
| Mobile | 100000/matched | all | 0.977 | 0.969 | +0.75 | +0.97 | +0.86 | [-0.51, +2.23] |
| Mobile | 100000/matched | line | 0.994 | 0.990 | +0.70 | +0.00 | +0.35 | [-4.11, +4.82] |
| Mobile | 100000/matched | infill | 0.960 | 0.947 | +0.78 | +1.95 | +1.37 | [-6.03, +8.77] |
| Mobile | 100000/selected | all | 0.979 | 0.969 | +0.50 | +1.51 | +1.01 | [-5.41, +7.42] |
| Mobile | 100000/selected | line | 0.995 | 0.990 | +0.50 | +0.40 | +0.45 | [-0.20, +1.11] |
| Mobile | 100000/selected | infill | 0.962 | 0.947 | +0.49 | +2.63 | +1.56 | [-12.06, +15.19] |
| Swin | 50000/matched | all | 0.976 | 0.970 | +0.43 | +0.65 | +0.54 | [-0.82, +1.90] |
| Swin | 50000/matched | line | 0.990 | 0.987 | -0.50 | +1.10 | +0.30 | [-9.87, +10.47] |
| Swin | 50000/matched | infill | 0.961 | 0.953 | +1.35 | +0.19 | +0.77 | [-6.62, +8.15] |
| Swin | 50000/selected | all | 0.976 | 0.966 | +0.69 | +1.24 | +0.97 | [-2.53, +4.46] |
| Swin | 50000/selected | line | 0.992 | 0.990 | +0.10 | +0.30 | +0.20 | [-1.09, +1.49] |
| Swin | 50000/selected | infill | 0.959 | 0.942 | +1.27 | +2.16 | +1.72 | [-3.96, +7.39] |
| Swin | 100000/matched | all | 0.980 | 0.970 | +0.89 | +1.21 | +1.05 | [-0.99, +3.08] |
| Swin | 100000/matched | line | 0.996 | 0.991 | +0.50 | +0.50 | +0.50 | [+0.50, +0.50] |
| Swin | 100000/matched | infill | 0.965 | 0.949 | +1.26 | +1.93 | +1.59 | [-2.62, +5.81] |
| Swin | 100000/selected | all | 0.979 | 0.973 | +0.89 | +0.44 | +0.66 | [-2.19, +3.52] |
| Swin | 100000/selected | line | 0.995 | 0.991 | +0.50 | +0.40 | +0.45 | [-0.19, +1.09] |
| Swin | 100000/selected | infill | 0.963 | 0.955 | +1.26 | +0.47 | +0.86 | [-4.19, +5.92] |

Identical target counts and training presentations control major confounders, while real-only supplies more real images by design. The same released image evaluation data are used. Source effects are conditional on these rosters and two optimization seeds. Neither equivalence nor independent run counts follow from these comparisons.

The real-only image-count comparison below holds optimizer updates and image source fixed. The 100K cohort adds unique images and shifts nominal class/pattern shares because of real stratum limits.

| Model | Slice | 100K − 50K seed 51 pp | Seed 52 pp | Mean pp |
| --- | --- | --- | --- | --- |
| Mobile | all | +1.52 | +0.00 | +0.76 |
| Mobile | line | +0.80 | +0.10 | +0.45 |
| Mobile | infill | +2.23 | -0.09 | +1.07 |
| Swin | all | +0.70 | +0.25 | +0.48 |
| Swin | line | +0.80 | +0.20 | +0.50 |
| Swin | infill | +0.60 | +0.31 | +0.46 |

## Full real-only catalogue

Both seeds for Mobile and Swin reached **322,543** unique real images in 5,040 updates, with 17 wrap exposures. Compare the two full rosters at 1,440 and 2,880 equal updates. The 5,040/7,512 rows compare one complete cycle for each roster. All comparisons here change nominal pattern/class composition and unique count with source. The endpoint also changes update exposure.

| Model | Real / natural horizon | Slice | Real F1 | Natural F1 | Seed 51 pp | Seed 52 pp | Mean pp | Descriptive seed interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mobile | 1440/1440 | all | 0.972 | 0.954 | +1.36 | +2.35 | +1.85 | [-4.45, +8.16] |
| Mobile | 1440/1440 | line | 0.985 | 0.968 | +1.81 | +1.68 | +1.74 | [+0.93, +2.56] |
| Mobile | 1440/1440 | infill | 0.959 | 0.939 | +0.91 | +3.02 | +1.96 | [-11.44, +15.36] |
| Mobile | 2880/2880 | all | 0.982 | 0.971 | +1.09 | +0.96 | +1.02 | [+0.15, +1.90] |
| Mobile | 2880/2880 | line | 0.992 | 0.991 | +0.40 | -0.20 | +0.10 | [-3.71, +3.90] |
| Mobile | 2880/2880 | infill | 0.972 | 0.952 | +1.79 | +2.12 | +1.96 | [-0.12, +4.03] |
| Mobile | 5040/7512 | all | 0.985 | 0.986 | -0.40 | +0.05 | -0.17 | [-3.03, +2.69] |
| Mobile | 5040/7512 | line | 0.993 | 0.995 | -0.20 | -0.10 | -0.15 | [-0.79, +0.49] |
| Mobile | 5040/7512 | infill | 0.976 | 0.978 | -0.60 | +0.20 | -0.20 | [-5.29, +4.90] |
| Mobile | selected/selected | all | 0.985 | 0.986 | -0.40 | +0.05 | -0.17 | [-3.03, +2.69] |
| Mobile | selected/selected | line | 0.993 | 0.995 | -0.20 | -0.10 | -0.15 | [-0.79, +0.49] |
| Mobile | selected/selected | infill | 0.976 | 0.978 | -0.60 | +0.20 | -0.20 | [-5.29, +4.90] |
| Swin | 1440/1440 | all | 0.980 | 0.963 | +1.13 | +2.29 | +1.71 | [-5.62, +9.04] |
| Swin | 1440/1440 | line | 0.991 | 0.976 | +0.89 | +2.19 | +1.54 | [-6.75, +9.83] |
| Swin | 1440/1440 | infill | 0.970 | 0.951 | +1.38 | +2.38 | +1.88 | [-4.48, +8.24] |
| Swin | 2880/2880 | all | 0.981 | 0.978 | +0.59 | +0.15 | +0.37 | [-2.42, +3.16] |
| Swin | 2880/2880 | line | 0.991 | 0.988 | +0.20 | +0.30 | +0.25 | [-0.40, +0.90] |
| Swin | 2880/2880 | infill | 0.972 | 0.967 | +0.99 | +0.00 | +0.50 | [-5.76, +6.75] |
| Swin | 5040/7512 | all | 0.984 | 0.988 | -0.60 | -0.10 | -0.35 | [-3.53, +2.83] |
| Swin | 5040/7512 | line | 0.991 | 0.995 | -0.10 | -0.60 | -0.35 | [-3.52, +2.82] |
| Swin | 5040/7512 | infill | 0.977 | 0.981 | -1.10 | +0.40 | -0.35 | [-9.88, +9.18] |
| Swin | selected/selected | all | 0.984 | 0.988 | -0.60 | -0.10 | -0.35 | [-3.53, +2.83] |
| Swin | selected/selected | line | 0.991 | 0.995 | -0.10 | -0.60 | -0.35 | [-3.52, +2.82] |
| Swin | selected/selected | infill | 0.977 | 0.981 | -1.10 | +0.40 | -0.35 | [-9.88, +9.18] |
