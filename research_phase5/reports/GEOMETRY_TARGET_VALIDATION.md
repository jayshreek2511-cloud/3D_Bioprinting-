# Geometry target validation

Projected liquid masks were read on the original 80 × 80 ray grid. For both phases, the harmonized procedure estimates a principal downstream direction, rejects insufficient or weakly elongated masks, and measures contiguous perpendicular spans at 16–21, 22–27 and 28–33 grid pixels from the approximate nozzle center. A station requires at least four valid contiguous slices. Compute median width and within-station spread over eligible spans. Infill receives no line width. The harmonized common gate has 194 listed fit/held cases. Among 10 cases with both optical and projected eligible measurements, median absolute width difference was 0.000 grid pixels.

Blender projection used the 32-point mesh ring at local z −1.033 and radius 0.607, corresponding to the front bore opening. The evaluated tracking camera projected it to 15.05 grid pixels with the base focal length and 17.31 under +15% magnification. This geometric reference is in the same image coordinates as the width measurements. Actual real calibration is unavailable. Among 56 paired held geometries with eligible base and zoom widths, median width increased 14.7%, while median absolute relative change of width/bore was 1.8%. Local sampling can still change under magnification and a visible edge need not coincide with a projected boundary.

C01 uses legacy /30 on common eligible cases, C02 uses harmonized width standardized on fit states, C03 divides by projected bore, C04 supervises eligible stations, and C05 adds width variation. They share the same model, draws and three optimizer seeds. Most fit scenes retain a fixed camera, so dividing by bore there is also a constant rescaling. The magnification check demonstrates the measurement property on held geometry. Differences in scale, station selection and optimization remain relevant to training.

| Arm | New real F1 ± SD | New path F1 | Palette F1 | Zoom F1 | False acceptance | False rejection | Auxiliary exposures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C01 | 0.744 ± 0.025 | 0.765 | 0.621 | 0.668 | 0.237 | 0.283 | 1200.000 |
| C02 | 0.746 ± 0.033 | 0.732 | 0.662 | 0.703 | 0.149 | 0.418 | 1200.000 |
| C03 | 0.758 ± 0.010 | 0.713 | 0.486 | 0.736 | 0.193 | 0.327 | 1200.000 |
| C04 | 0.735 ± 0.016 | 0.782 | 0.597 | 0.762 | 0.193 | 0.373 | 3538.667 |
| C05 | 0.732 ± 0.015 | 0.752 | 0.613 | 0.705 | 0.282 | 0.240 | 2400.000 |
