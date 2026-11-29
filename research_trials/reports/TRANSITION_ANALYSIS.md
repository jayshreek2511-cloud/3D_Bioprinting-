# Transition analysis

The controlled bakes tested 2→4, 4→2, 2→3 and 3→4 at frames 48, 160 and 334 in configurations A and C. Each transition has 2/3/4 constant-scale controls sampled at the same path position and times, where applicable. Measurements include full projected area, a central 20 × 20 area proxy, and three downstream station windows when a contiguous line can be isolated. Steady, pre-step and post-step states are marked in the manifest.

- At frame 48 in A, a 2→4 step gave 374 projected pixels at the command frame versus 270 and 561 in the start and end controls. Central area was 197 against endpoint controls 96 and 217. At offset 24, central area reached the scale-4 control (224) while total area remained below it (695 vs 733).
- At the same anchor, falling 4→2 gave 559 at offset zero versus 561 and 270 in the controls. At offset 24, central area matched the scale-2 control (100) while total area was still higher (465 vs 400).
- At the line position anchored at 160, the 2→4 and 4→2 projected areas reached the matched destination areas by offset 24 (664 and 519). The corresponding trajectories in C produced closely similar values.
- At the infill position anchored at 334, the 2→4 full area at offset 24 was 1,707 against destination 1,839, and the 4→2 area was 1,677 against destination 1,522. The preceding footprint still affects the image. Smaller steps are available in the matched table and show the same need for position-specific controls.

The central window approximates a nozzle-relative neighborhood. Downstream measurements respond to where deposited liquid moves through the camera view. This experiment cannot decompose physical fluid lag from transport and changing visibility. The evidence concerns apparent geometry along this simulated path and establishes no real-printing response time.

A single-frame logistic screen used only a mask-derived feature vector (area, central area, boundary, opacity proxy and station widths), with a steady control matched at the same command and frame. It achieved 0.576 balanced accuracy on 144 paired rows in C after fitting on 144 in A. This is weak separation even with oracle projected geometry and the same path. The design does not establish reliable single-RGB-image identification of history.
