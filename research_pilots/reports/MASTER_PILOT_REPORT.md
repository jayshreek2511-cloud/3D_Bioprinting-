# Master pilot report

A minimally changed copy of the public FLIP scene ran on Blender 5.2.3. The extended line bake, a source-engine EEVEE comparison, fixed-geometry appearance interventions, separate scale and camera interventions, a step response with constant controls, and three infill frames all produced usable evidence. The smoke test found a case where Blender reported success while rendering the domain cage. The original files and CNN remained untouched.

| Pilot | What ran | What the evidence supports |
|---|---|---|
| A. Reproduction | Scene inspection, reduced smoke, 700 px EEVEE/Cycles pilots, fixed keyframes and all-frame label-order replay | Local workflow is executable. The old and corrected label orders disagree at nine frames for this seed. Release-wide label error is unknown. |
| B. Counterfactuals | Fixed-camera light and shader pairs, camera shifts and separate scale bakes | Four rendered appearance interventions preserved world mesh and projected material mask/depth. Changing camera preserved geometry while altering projection. |
| C. Command versus geometry | Three scales at one matched line frame, step and two constant controls, three infill frames | More scale increased apparent width at frame 96. At the step, global area began changing before remote width matched the high control. Infill coverage and boundaries are measurable. |
| D. Provenance | Audit manifest and source review, G-code scan, public resource recheck | All release stems are numeric. The released transformations discard identifying links. Independent real run split and full synthetic bake IDs remain unavailable. |
| E. Duplicate-aware evaluation | Exact-release evidence, transform-aware indexed retrieval, 192 edge comparisons | 42 confirmed exact cross-split groups are synthetic line. At radius six a similarity component held 2,345 of 2,400 baseline images. Perceptual groups cannot stand in for runs. |
| F. Annotation | 240 blind cases, 48 double-review cases, polar sensitivity | Detector candidate coverage is 228/240. Center shifts change polar representations. Genuine reviewer errors and repeatability remain unmeasured. |
| G. Trials | Updated feasibility for T01–T15 | Run provenance and genuine geometry annotation need resolution before evaluating models. Counterfactual and temporal studies merit repeated control experiments. |

## Deliverables

- [Blender reproduction](BLENDER_REPRODUCTION.md)
- [Counterfactual rendering](COUNTERFACTUAL_RENDERING.md)
- [Command and geometry alignment](COMMAND_GEOMETRY_ALIGNMENT.md)
- [Provenance recovery](PROVENANCE_RECOVERY.md)
- [Duplicate-aware evaluation](EVALUATION_FEASIBILITY.md)
- [Annotation protocol](GEOMETRY_ANNOTATION_PROTOCOL.md)
- [Updated trial matrix](UPDATED_RESEARCH_TRIAL_MATRIX.md)
- [Unsent author request](AUTHOR_DATA_REQUEST_DRAFT.md)
- [Executive handoff](EXECUTIVE_SUMMARY_FOR_CHATGPT.md)
- [Reproduction commands](../scripts/REPRODUCE.md)
- [Working annotation packet](../annotations/README.md)
- [Rendered interventions](../figures/controlled_comparisons.jpg), [official comparisons](../figures/official_comparison.jpg), [line masks](../figures/geometry_masks.jpg), [infill masks](../figures/infill_examples.jpg), [temporal response](../figures/transition_response.png), [registration review](../figures/registered_examples.jpg), and [polar examples](../figures/polar_examples.jpg)

## Limits

The mask and depth artifacts are independently projected liquid mesh buffers. The shipped pilot has no segmentation validation against visible rendered pixels or real deposition. The background proxy and camera blur are image-space derivations. Scene intervention strength and transition dynamics come from a small number of trajectories and bakes. Publisher supplements and original image lineage were unavailable. No independent final test set was certified, no human annotations were added and zero models were trained.

Official image examples are from *Synthetic and real imagery of extrusion from bioprinter*, Kelly, Sergis, Ventura i Blanco, Mason and Daly, v1, CC BY 4.0. Examples are resized or labeled. Pilot renderings derive from the authors' released scene. [Dataset](https://zenodo.org/records/13939763) · [Scene release](https://zenodo.org/records/13981630)
The local workspace holds all 56 image records and source artifacts. The share bundle includes comparison panels and representative individual renders, masks and depth files listed in its preview index.
