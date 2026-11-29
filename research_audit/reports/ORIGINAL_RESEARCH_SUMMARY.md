# Original research and resource provenance

Kelly, Sergis, Ventura i Blanco, Mason and Daly, *Autonomous Control of Extrusion Bioprinting Using Convolutional Neural Networks*, Advanced Functional Materials 35, 2424553, online 5 March 2025. The journal article is CC BY-NC. Its §2.1, §2.2, §4, and Figures 1–3 support the findings below. [Version of record](https://advanced.onlinelibrary.wiley.com/doi/10.1002/adfm.202424553)

| Resource | Version and license | Official payload |
|---|---|---|
| Synthetic and real imagery of extrusion from bioprinter | v1, 16 Oct 2024, CC BY 4.0, DOI 10.5281/zenodo.13939763 | sub-buildplate-images.zip, 6,512,228,340 bytes, MD5 daed76ffe746e7c163a4107e846b05ea |
| psykodan/aiPRINT: Published code | Publication, 23 Oct 2024, Zenodo CC BY 4.0, DOI 10.5281/zenodo.13981630 | psykodan/aiPRINT-Publication.zip, 2,817,454 bytes, MD5 9d4afbc1fd4443f23a74e9e85b4b2017 |

[Dataset record](https://zenodo.org/records/13939763) · [Dataset file API](https://zenodo.org/api/records/13939763/files/sub-buildplate-images.zip/content) · [Software record](https://zenodo.org/records/13981630) · [Tagged author source](https://github.com/psykodan/aiPRINT/tree/Publication)

## Collection and labels

- Modified Prusa MK3S+, Puredyne kit B progressive cavity extruder, clear build plate. A synchronized second X axis carried a Raspberry Pi global-shutter camera (SC0715) with the CAM011 macro lens, pointed upward at the nozzle. A white frame around the nozzle was used to improve contrast. Real acquisitions were 1280 × 720 at 24 fps and were processed around the nozzle into 224 × 224 inputs. Nominal dataset nozzle was 20G, 603 µm bore. The 17G and 23G and conical/straight examples appear in robustness work. Per-image gauge and camera calibration are unavailable.
- The real image dataset used dyed, cell-free 10% w/v alginate. Lower-concentration alginate, collagen, and Pluronic were tested separately during deployment work.
- Good nominally corresponds to deposited filament width matching the nozzle bore. Real class labels are assigned by high, nominal, or low commanded extrusion in programmed path regions. Multiple degrees of elevated/reduced command were grouped into Over/Under. A reported model transition near a 0.36-bore-width deviation is deployment behavior, with no evidence of a release labeling tolerance.
- Single-line paths included circles and squares with isolated filaments. Solid infill adds neighboring paths and material merging. Individual filament edges can be less identifiable in infill.
- Blender used a fluid emitter at the moving nozzle, a transparent plane, and a FLIP approximation. Renderer labels are thresholded emitter scale. The released generation script has a frame ordering caveat documented in the simulation report.
- The paper describes 80:20 outer train/test and a further 80:20 split of train for development. The two outer splits are materialized in the ZIP. The released training code derives validation at image level with Keras and seed 123. Published run assignments and validation file lists are unavailable.
- Xception, ResNet50V2, MobileNetV3 and VGG19 were assessed with accuracy, precision, recall and F1. The paper reports holdout performance mostly above 90%, with synthetic infill above 85% and VGG19 infill transfer failing. The separate live evaluation used five runs per model and reported about 90% line and 75% infill for transferred Xception. The paper specifies SGD, 100 maximum epochs and patience 20. For example, released initial Xception line sets a 1,000-epoch cap, SGD, patience 20 on validation accuracy, and calculates unused class weights. Exact run configurations require archived histories.

[Paper methods and results](https://doi.org/10.1002/adfm.202424553) · [Published training source](https://github.com/psykodan/aiPRINT/tree/Publication/02%20CNN%20Training)

## Supplements

Publisher lists a 9 MB DOCX and Movies S1–S3 at 13.1, 12.1 and 13.4 MB. Direct downloads returned HTTP 403 from the environment. The paper and software archive were accessible. Figure S1 and supplemental movies could therefore only be described from the article's references. See the resource inventory for endpoint URLs. [Supporting information list](https://advanced.onlinelibrary.wiley.com/doi/10.1002/adfm.202424553#support-information-section)
[Preprint landing page](https://www.biorxiv.org/content/10.1101/2024.12.07.627315v1). The preprint supplement endpoint was also unavailable during the audit.


## Related hardware documentation

The cited precursor is Sergis et al., *In-situ quality monitoring during embedded bioprinting using integrated microscopy and classical computer vision*. Its GPL-2.0 companion repository has a hardware overview image, classical image-analysis code and scripts. It covers a separate embedded-printing experiment. No verified mapping connects its examples to the 610,696-image release. [Hardware paper](https://doi.org/10.1088/1758-5090/adaa22) · [Companion code](https://github.com/vsergis/In-situ-quality-monitoring-during-embedded-bioprinting-using-integrated-microscopy-and-classical-CV)

## Numerical results in the released plotting code

These are percentage constants in 03 CNN Evaluation/accuracy_barchart.py. Raw predictions, exact selected evaluation image IDs and checkpoints were absent. This legacy chart supplies precise archived values without proving that each constant is the final Figure 2 result.

| Architecture | Synthetic line / infill | Real line / infill | Transfer line / infill |
|---|---:|---:|---:|
| VGG19 | 92.4 / 87.5 | 98.4 / 95.8 | 98.3 / 56.1* |
| MobileNetV3Small | 93.8 / 87.4 | 98.7 / 95.7 | 98.3 / 96.1 |
| ResNet50V2 | 91.9 / 87.7 | 98.5 / 96.8 | 97.9 / 95.9 |
| Xception | 93.4 / 87.3 | 98.6 / 96.3 | 97.9 / 95.8 |

*The paper identifies VGG19 infill transfer as failed and excludes it from Figure 2. The legacy 56.1 entry is retained solely as a released code value.

The evaluation script uses batches of 64 and caps model evaluation at 100 batches from the test folder, so script evaluation does not necessarily cover an entire official test partition. Figure 2b describes 512 imaged classifications. Released training uses MobileNetV3Small specifically, random initialization for initial stages and a flattened backbone followed by two 512-unit dense layers in the inspected scripts. Transfer variants load the synthetic checkpoint before real fitting. The plotting script labels ResNet50V2 as ResNet50. [Evaluation code](https://github.com/psykodan/aiPRINT/tree/Publication/03%20CNN%20Evaluation) · [Figure 2 and live evaluation](https://advanced.onlinelibrary.wiley.com/doi/epdf/10.1002/adfm.202424553)
