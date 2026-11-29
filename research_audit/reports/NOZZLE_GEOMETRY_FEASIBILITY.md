# Nozzle geometry and ordinal feasibility

The baseline sample was chosen with seed 13939763, eight images in each of 12 domain–pattern–class strata. All 96 were visually reviewed at contact-sheet scale. The central aperture or surrounding ring was apparent in sampled examples. The center looks approximately fixed but varies within the crop, and deposited material has a broad range of in-plane orientations. Under cases sometimes have no clearly connected filament. Real rings vary in blur, glare, colored material overlap and apparent size. Synthetic images show cleaner, consistent concentric rings, although segmentation artifacts occur. These 96 examples come from the balanced public subset.

A fixed central Hough filter proposed candidates on 86/96. In the first selected image of each stratum, a manual qualitative check agreed with the center of all ten returned candidates, giving center agreement on 10/12 overall. The two misses were real infill. Boundary selection varied between inner-like, outer-like and ambiguous rings. These are single-reviewer center judgments from overlays, with no independent landmark annotation or claimed physical boundary accuracy. See the manual-review CSV and corresponding panel. Color-threshold contours often include the nozzle ring, previous infill, and color artifacts. Area and contour irregularity columns refer to algorithm candidates.

| Feature | Feasibility |
|---|---|
| Nozzle-relative embeddings or attention | Conditional. Compare annotated center and fixed midpoint before introducing learned landmarks. |
| Polar transforms | Technically feasible. Test correct center, jitter and planar baseline. Polar plots using midpoint explicitly show fallback. |
| Normalized coordinates | Conditional on a consistent visible reference diameter. Mixed boundaries bias scale. |
| Filament width | Isolated, separated line segments are candidates. Mark two edges perpendicular to local filament axis outside the nozzle footprint. Withhold when fused or occluded. |
| Material area and radial distribution | Conditional on separating nozzle and fresh extrusion. Infill may require temporal information or paired masks. |
| Contour irregularity | Conditional on reliable material masks and stability to border clipping and smoothing. |

On real images an upward perspective reduces typical obliquity but refraction, contact plane differences, lens distortion, crop resizing and augmentation remain possible sources of bias. No camera calibration or per-image reference is verified. Physical width is withheld. The nominal 603 µm bore cannot calibrate pixels unless the same physical boundary and plane are verified.

Under → Good → Over is an ordering of nominal amount relative to target. It is unsuitable as an ordering of defect severity. The real labels are command-zone proxies. The synthetic labels reflect emitter scale. Width can be associated with labels in isolated lines, but fused infill and delayed fluid response break one-to-one correspondence. The exploratory charts show candidate area, radius and irregularity by stratum. They cannot establish class separation for validated geometry. The contour algorithm did not supply filament widths. A separate manual, single-reviewer pilot picked approximate edge-to-edge cross-sections on ten usable line examples from twelve reviewed. Apparent real Under was 55 px, Good 59–60 px and Over 87–94 px. Synthetic Under was 31–50 px, Good 51 px and Over 67–81 px. Two widths were withheld for disconnected material or a clipped turn. These deliberately small, uncalibrated measurements suggest a directional width signal in isolated lines and show why separability needs an independent, blinded sample. Infill widths were withheld.

[Paper definitions and camera setup](https://doi.org/10.1002/adfm.202424553)

A separate independent selection of 96 processed images from the full release returned central circle candidates in 90 cases. The first case per release stratum was also reviewed. All twelve candidate markers fell near the visible aperture center by qualitative inspection, with off-center borderline examples in real infill. The 24 reviewed frames across both samples were distinct. The combined manual agreement was 22/24, while boundary choice remained inconsistent and none of these judgments validates bore diameter.

Selected circle centers were much closer to the crop midpoint in synthetic images (median about 1 px in both patterns) than in real images (about 14–16 px in infill and 20 px in line). All 16 no-circle cases across the two 96-image pilots were real infill. These detector outputs motivate separate controls for centered crops, real center localization and filtered measurements.
