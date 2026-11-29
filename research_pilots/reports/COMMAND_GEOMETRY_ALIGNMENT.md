# Command and geometry alignment

## Fixed scale at the same line frame

At frame 96, the mask ray grid is 112 × 112. Width is the median length of a single contiguous liquid segment on vertical cross-sections in columns 6–28, away from the nozzle. At least 18 of the 23 sections must be eligible. These stations suit the visible horizontal line in this pilot. The apparent measurements are in grid pixels.

| Emitter scale | Nominal label | Liquid mask area (px²) | Median width (px) |
|---|---|---:|---:|
| 2.0 | Under | 822 | 15 |
| 3.0 | Good | 1,047 | 18 |
| 4.0 | Over | 1,426 | 23 |

The response is ordered in this one aligned frame and does not establish linearity, physical flow rates or geometry-based class boundaries. The source labels threshold scale at 2.5 and 3.5. No geometric thresholds were chosen. The apparent bore is visually identifiable but its verified scale is unavailable, so widths are not nozzle-normalized.

## Temporal response

The deterministic trajectory step changed scale 2→4 at frame 48. Fixed scale-2 and scale-4 controls used the same camera, frames, path, bake range and grid. Frame 47 step area matched the low control at 514 pixels. At frame 48 the step area was 743, between the same-frame controls at 534 and 1,106. At frame 52 the step line was 13 px wide at the remote stations, matching the low control while the high control was 23 px. At frame 64, the step width reached 16 px, between 14 and 23. By frame 80 the step and high control station widths were both 23 px, with areas 1,408 and 1,405.

The immediate area change and later downstream width change distinguish local/dynamic geometry from the command at the same frame. Width depends on where earlier material was deposited and transported in the view. These samples cannot establish a universal time constant, fluid-only delay or behavior of real printing. Incorrect one-frame labels from the original reader are a separate effect from this material history.

## Infill

An additional scale-3 bake sampled frames 330, 365 and 405, in the original script's infill range. Full mask coverage was 29.8%, 38.7% and 36.3%. Coverage in the central 64 × 64 region was 41.7%, 53.9% and 54.4%. The masks had no fully enclosed holes. Open gaps and separate structures remain visible, so zero holes does not indicate complete fill. The projected outline length changed from about 359 to 341 grid pixels. Merged material contributes to the same current-frame footprint. Pass-specific accumulation and overlap require lineage or per-pass masks and were withheld. Isolated-line widths were not calculated for infill.

Evidence is available in the mask panels, transition plot, paired-data JSON and transition table.
An independently repeated bake under the same local configuration produced the same world-mesh hash at frame 96 for both scale 2 and scale 4. This confirms local geometry repeatability for those two endpoints.
