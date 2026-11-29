# Counterfactual rendering

The primary comparison uses the scale-3 bake at frame 96 with fixed scene geometry and camera. Mesh identity was verified by hashing evaluated world-space liquid vertices and polygon connectivity. At 112 × 112, camera rays were intersected with the evaluated liquid mesh to produce a material-only mask and positive ray distance in Blender units. Zero is a miss. The buffers intentionally ignore nozzle, plate and refraction, allowing the material geometry to be measured through occlusion. They are geometry diagnostics rather than Blender's rendered visible-object ID or compositing depth pass.

| Fixed-frame intervention | Mean absolute RGB change, 8-bit units | Mesh, mask and depth |
|---|---:|---|
| Double Sun energy | 19.977 | Identical |
| Rotate Sun around Y by 0.35 rad | 2.852 | Identical |
| Liquid base color to blue | 10.172 | Identical |
| Change liquid roughness | 0.092 | Identical |
| Pixel-space Gaussian blur | 1.013 | Shared source buffers |
| Recolor bright neutral background pixels | 8.682 | Shared source buffers |

The first four images were separately rendered. The final two were postprocessed from the same original RGB image. The background method is a pixel-selection proxy with possible effects on neutral scene regions. It did not test a rerendered background shader. Roughness created a very small change with this camera, light and shader, so it is a weak intervention in this configuration.

Camera changes kept the evaluated world-space liquid mesh identical and changed projected masks and depth. Focal length ×1.12, horizontal optical shift +0.035, authored position +1 Blender unit on X, and authored rotation +0.025 rad on Y were tested individually. Projected liquid hit pixels were 1,172, 976, 998 and 1,039 respectively, versus 1,047 in the reference. The color centroid of the rendered magenta ring is reported as an apparent-location proxy because deposited material can obscure part of that ring.

In the geometry experiment, separately baked scales 2, 3 and 4 at frame 96 changed projected area and apparent width. Frame, camera and scene settings were held fixed. The paired-data JSON identifies geometry, appearance, camera and bake. It also carries output paths, mask and depth hashes, apparent measurements and failure status. An operator success with the short low-resolution scale-2 bake was rejected for producing the domain cage. Geometry-preserving appearance variants are supported for this one source frame. Generalization to other trajectories, viewpoints and real extrusion remains to be tested.
