# Descriptive domain gap

The pilot uses 48 real and 48 synthetic frames from the public subset, balanced by pattern and class. Medians of image-level features are shown below. Brightness and contrast are in 8-bit grayscale units. Edge density is the Canny edge fraction. Texture is intensity histogram entropy, which is a proxy and does not capture spatial texture. Sharpness is Laplacian variance and responds strongly to edges and artifacts.

| Feature | Real | Synthetic |
|---|---:|---:|
| Mean R / G / B per image | 165.8 / 150.9 / 158.5 | 173.3 / 176.2 / 166.7 |
| Brightness | 156.7 | 165.8 |
| Contrast | 62.2 | 52.1 |
| Saturation on OpenCV 8-bit scale | 107.3 | 95.6 |
| Edge density | 0.0276 | 0.0181 |
| Laplacian variance | 96.4 | 228.0 |
| Grayscale entropy | 6.58 | 3.96 |

Images have 224 × 224 RGB resolution in both domains. Real views show irregular shading, dirt-like speckle, specular highlights and fuzzier nozzle boundaries. Synthetic views generally have a flat background, smooth rings, crisp edges and occasional stepped surface artifacts. Broad sections of deposited material and overlapping passes are common in infill. The comparison figures match only class and pattern.

Background texture, crop corners, scanner or renderer artifacts, and hue are potential shortcuts. Source and class are associated at corpus level, especially for synthetic Over and real Good. Cramer's V between domain and class is 0.445 in line and 0.356 in infill based on the directory counts. This corpus association cannot show which visual features a model would use. Augmentations may change background and interpolation at class-specific rates if source composition differs. The stratified sample plots compare each feature within pattern and class, but with eight per cell and unknown dependencies they cannot establish real class-conditional invariance or effect sizes. A pilot should compare background-only, center-only and color-suppressed views on independent grouped development data and test how conditioning on pattern changes errors.


## Release appearance sample

A second descriptive sample used 300 images per domain–pattern–class stratum (3,600 total). Median real versus synthetic comparisons were grayscale edge density 2.74% versus 1.73%, Laplacian variance 95.6 versus 221.9, grayscale entropy 6.60 versus 4.00, and average horizontal grayscale difference 1.85 versus 1.23. These differences agree with visually textured real images and cleaner but sharper simulated boundaries.

Low-saturation, nonblack corner pixels had median brightness around 217–219 across real strata and around 206 across synthetic strata. Corner mean brightness varied with class within pattern (real line Under 216.8, Good 212.0, Over 206.5, synthetic line Under 205.7, Good 205.8, Over 194.1). These unmasked corners sometimes contain material, so their label association could reflect genuine filament coverage. The low-saturation corner measure mainly separated domains. Near-black corner medians were zero throughout, so this statistic alone supplies little evidence of class-level clipping shortcuts. These are descriptive sample comparisons without independence-adjusted inference.
