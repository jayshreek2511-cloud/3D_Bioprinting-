# Explainability findings

COMPLETED for 14 deliberately selected cases, including correct examples of each class, high-confidence errors and low-confidence cases from both domains. Real selection uses saved development logits; synthetic selection uses the clean stress panel and is training-exposed. This is an illustrative, outcome-stratified sample. selection.csv records the selection reasons.

The Swin input gradient of the predicted-class logit multiplied by normalized input gives a signed channel attribution, displayed as absolute magnitude summed over channels. Gray occlusion tests 16 non-overlapping 56 × 56 tiles and measures target-logit changes. Local replacement copies the adjacent tile into the highest- and lowest-impact gray-occlusion locations. The figures show source thumbnails and attribution overlays with tile maps. Source images by Kelly et al. are from the [released dataset](https://zenodo.org/records/13939763). Attribution panels are transformed visualizations for analysis.

Mean Spearman similarity was 1.000 for repeated gradients, -0.001 after full parameter randomization, and 0.825 after small input noise. These checks use absolute gradient × input maps and one random initialization. The randomized network is solely a sanity control.

Adjacent-patch replacement flipped 5/14 predictions for the highest-impact tile and 1/14 for the lowest. Mean target-probability changes were -0.184 and 0.076. Tiles were selected using the same gray-occlusion responses, so this comparison is exploratory and selection-biased.

The visual panels include filament and nozzle-adjacent content, but there are no validated region masks or expert annotations. No foreground/background partition was invented. Gray masking and patch replacement introduce distribution shift. The evidence shows sensitivity to local regions, with no reliable attribution of dependence to physical structures versus background. Integrated gradients and attention rollout were not executed.
