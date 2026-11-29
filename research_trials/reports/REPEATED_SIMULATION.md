# Repeated simulation

## Configuration and coverage

Blender 5.2.3 opened a hash-verified copy of the authors' scene. The seven tested scale values were 1.5, 2.0, 2.5, 3.0, 3.5, 4.0 and 5.0. All sweeps used grid resolution 50, the authored nozzle/camera path, and three numerical FLIP blending ratios A 0.97, B 0.88 and C 0.78. These are three numerical configurations of one trajectory. The swept curves are similar across configurations, so this is a restricted numerical robustness check with limited perturbation strength. Units remain simulator/projected pixel units. [Original simulation release](https://zenodo.org/records/13981630)

The acquisition covered 21 constant-scale and 24 transition bakes. Summed bake stages took 1,917 s across concurrent processes. Blender reported completed data and mesh operations. The scale-1.5 early line frames produced six empty camera projections, two per numerical setting. They were excluded before rendering. All line/infill frames used the source segmentation of path intervals, with frames 316–757 designated infill.

| Configuration | Complete line frames with nondecreasing area | Complete infill frames with nondecreasing area | Line frames with nondecreasing mid-station width among at least three eligible scales |
|---|---:|---:|---:|
| A | 5 / 6 | 6 / 7 | 8 / 8 |
| B | 5 / 6 | 5 / 7 | 8 / 8 |
| C | 5 / 6 | 5 / 7 | 8 / 8 |

These are within-configuration descriptive counts of correlated frames. Non-monotonic infill snapshots show why total projected coverage cannot substitute directly for command amount. Frame-wise widths are selected from contiguous sections in one of four quadrants and may tolerate different directions for different scales. Infill uses central-window coverage and projected boundary length. The boundary statistic is a 4-connected count of pixel transitions in the 80 × 80 mask. World mesh hash, projected area, local coverage, path position, width variation and eligibility are in the measurement manifest.

## Appearance and camera

Across 405 sampled bake/frame states, changing liquid base color altered RGB by a median 17.04 gray-level units in mean absolute channel difference. The 254 light renders changed intensity and direction together and had a median RGB change of 14.51. The 151 held-palette renders (different color and light level) had a median change of 18.70. Each respective world mesh, projected liquid depth and opaque-nozzle proxy buffer was identical to its base. A separate true world-background shader edit on 12 valid frames preserved the same geometry and buffers with RGB change about 2.8–3.8. The retained appearance threshold is 0.5 mean absolute RGB units. All 42 combined displacement/magnification camera changes retained the world mesh and changed its projection. Blur and seeded sensor noise are explicitly image-space previews.

Compared with the original gray background, the tinted background shader mainly changes RGB appearance in neutral areas. This result covers one support plane and camera. Neither its distribution nor numerical FLIP stability establishes real-domain coverage.
