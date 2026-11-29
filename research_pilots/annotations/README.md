# Blinded geometry annotation packet

Open the JPG named by blind_id from the images folder. Use the unscaled 224 × 224 coordinates, x from left and y from top, pixel centers 0 to 223. Keep the linked source key and detector outputs outside reviewer access. Source appearance may still reveal domain or pattern.

Complete primary_reviewer.csv for a single full-panel review. The 48 IDs in independent_A.csv and independent_B.csv are the same order. Share the two files separately and ask reviewers to record observations without discussing examples. The input CSVs are deliberately blank apart from blind_id. Save completed copies under new names.

- For visible aperture, place center at the apparent midpoint of the inner opening. If visibility supports only an approximate point, set confidence to low and explain. Use blank coordinates when a point cannot be defended.
- Use yes, no or uncertain for visibility and eligibility fields. Identify outer and inner visibility separately. Mark the deposited material even when it partly covers a nozzle edge.
- For a single isolated, visible filament segment, estimate its tangent angle clockwise from positive x. Measure width only outside the nozzle footprint at a traceable segment with separable boundaries. Record two endpoints perpendicular to the local tangent. Keep pixel units.
- Fresh-material segmentation is eligible when newly deposited material can be separated reliably from other deposited material on one image. Mark infill merging and occlusion separately.
- Use high, medium or low confidence. For ineligible values record a concise reason such as ring obscured, overlapping passes, no attached strand, clipping or uncertain edge.

Retain the original independent responses. Summarize disagreements prior to joint adjudication. Use both blind reviewer files for geometry validation and manually anchored polar examples once genuine entries are available.
