# Multiscale decision

The predeclared validation gate opened. The fine-minus-coarse attention deltas on line were +0.78, +1.08, +1.98 points, and on infill -5.13, -1.71, -2.60. In two seed pairs the fine grid improved line and lost infill by at least one point. This evidence justifies a small complementary-scale test.

F01 uses the same 128-dimensional attention, projection, position table and channel block across the native and pooled views. F02 uses the same static separable mixing scheme in both paths, resizing its input-independent spatial maps to the coarse grid. The coarse position table is derived by pooling the fine positions. Both heads average the two token summaries before their shared readout. F01 and F02 differ by 26 active parameters. The single-grid controls remain M02 and M03. Equal update counts and sampling are verified.

| Contrast | Endpoint | Seed 51 | Seed 52 | Seed 53 | Mean pp | Seed interval | Image interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fusion attention minus coarse | all | -2.22 | -4.90 | +0.92 | -2.07 | [-9.31, +5.17] | [-2.96, -1.16] |
| fusion attention minus coarse | line | -1.48 | -3.71 | +1.94 | -1.08 | [-8.16, +5.99] | [-2.18, +0.07] |
| fusion attention minus coarse | infill | -3.01 | -6.22 | -0.06 | -3.10 | [-10.75, +4.55] | [-4.49, -1.78] |
| fusion attention minus fine | all | -0.57 | -8.00 | +1.12 | -2.48 | [-14.53, +9.56] | [-3.41, -1.58] |
| fusion attention minus fine | line | -1.03 | -6.44 | +0.61 | -2.29 | [-11.45, +6.88] | [-3.40, -0.99] |
| fusion attention minus fine | infill | -0.10 | -9.83 | +1.64 | -2.76 | [-18.12, +12.59] | [-4.17, -1.39] |
| fusion attention minus static | all | -4.74 | -3.95 | +3.30 | -1.80 | [-12.80, +9.21] | [-2.78, -0.74] |
| fusion attention minus static | line | -2.81 | +2.32 | +3.01 | +0.84 | [-7.06, +8.74] | [-0.64, +2.02] |
| fusion attention minus static | infill | -6.64 | -10.37 | +3.60 | -4.47 | [-22.43, +13.49] | [-6.18, -2.69] |
| fusion static minus coarse attention | all | +2.52 | -0.96 | -2.38 | -0.27 | [-6.54, +5.99] | [-1.26, +0.71] |
| fusion static minus coarse attention | line | +1.33 | -6.03 | -1.07 | -1.92 | [-11.24, +7.40] | [-3.27, -0.47] |
| fusion static minus coarse attention | infill | +3.63 | +4.15 | -3.66 | +1.37 | [-9.48, +12.22] | [-0.19, +2.95] |

This dual-grid experiment tests simple fusion with a shared encoder. It does not cover cross-attention between scales. The result does not change the validation-selected model lineup for efficiency, simulation or reliability.
