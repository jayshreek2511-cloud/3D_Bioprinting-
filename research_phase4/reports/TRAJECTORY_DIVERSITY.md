# Trajectory diversity

The Phase 3 simulation was copied by hash. The replacement path was authored as a Blender poly curve and assigned to the nozzle's Follow Path constraint. Emitter and camera tracking remained connected to the original nozzle. A fixed normalized path progression was keyframed with linear interpolation. Each family passed a scale-3 smoke bake before producing the larger set.

| Path | Authored intervention | Bake/frame states | Use |
|---|---|---:|---|
| Straight | Diagonal segment | 38 | Fit and reserved palette bakes |
| Arc | Curved elliptical segment | 28 | Held trajectory |
| Parallel tight | Three passes with 7-unit spacing | 38 | Fit and reserved palette bakes |
| Parallel wide | Three passes with 14-unit spacing and rotated travel | 28 | Held trajectory |

All four retained the source FLIP ratio 0.97 and grid 50. Bounds, nozzle projection, valid liquid vertices and nonempty liquid masks were checked per frame. Maximum nozzle projection displacement from midpoint was 0.00024 in U and 0.00035 in V (normalized image coordinates). Realism and calibration remain unverified. Summed smoke and production bake-stage time was 557 s across overlapping CPU processes.

The frozen new set contains 340 renders, 132 bake/frame states and 130 unique mesh hashes, over 24 production bakes. The fit, held-trajectory and held-appearance partitions contain 56, 56 and 20 states respectively. Bake groups remain intact. Pixel and mesh identities were screened against the fit partitions. The trajectory comparison uses base appearance on unseen arc and wide-pass paths. The palette comparison uses reserved transition bakes on fit path families and measures base and new palette on those same held states. This separates palette change from the held-trajectory condition. Numerical settings stay fixed across the Phase 4 route conditions. All three nominal classes are represented in each evaluation condition, with unequal counts in the manifest.

Line widths require an elongated projected mask, an estimated principal direction and contiguous perpendicular station spans. Infill uses coverage. The fixed-camera base/color and palette pairs were checked for identical liquid mesh and projected depth. Some Phase 3 measurements retained for pooled training use the prior axial station method. This instrumentation difference limits absolute width comparisons across phases. All render and target paths remain locally available, with representative output in the lightweight bundle.

