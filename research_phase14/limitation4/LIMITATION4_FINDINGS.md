# Limitation 4 findings

## Method and evidence

The Phase 11 frozen manifest and prediction IDs were aligned and the original checkpoint SHA-256 verified. The 122,380 official-test predictions were reused for retrospective sensitivity reporting only. No new model or threshold was selected using test labels. Existing Phase 11 dHash thresholds 3, 4 and 6 were retained.

The frozen fit roster contains 480,725 images. Its byte and decoded hashes are unique. Within the official test, 25 excess byte-identical rows occur, 13 real and 12 synthetic. No exact fit-to-test hash matches were found for either domain. See [duplicate relationships](duplicate_relationships.csv) and [class distribution](duplicate_class_distribution.csv). These are comparisons of stored hashes.

| Filter | Retained | Macro F1 |
| --- | ---: | ---: |
| Released | 122,380 | 95.240% |
| Exact filtered | 122,290 | 95.235% |
| dHash distance > 3 | 36,944 | 94.476% |
| dHash distance > 4 | 22,686 | 94.084% |
| dHash distance > 6 | 6,839 | 93.540% |

[Metrics and image bootstrap intervals](perceptual_metrics.csv) · [Class precision, recall, F1, confusion matrices and strata](class_and_stratum_metrics.json) · [Figure](similarity_sensitivity.png)

The bootstrap uses 2,000 unstratified image-level multinomial draws. These intervals condition on the frozen predictions and assume independent images. The increasingly restrictive subsets differ in composition. The F1 change cannot quantify leakage causally.

## Lineage and independence

The source manifest has no verified printing-run, source-image, source-video, material, nozzle or camera identifiers in the inspected fields. Augmentation-directory labels indicate folder structure. They do not identify original images. No verified acquisition-session, printer or experiment identifiers were established. [Field inventory](lineage_inventory.json)

A physical-run-disjoint evaluation and valid physical-run bootstrap require acquisition identifiers or independent data. These remain unexecuted. We constructed exploratory dHash connected components on 256 development queries at distances 3, 4 and 6. The component bootstrap reports accuracy under proxy grouping only. Components can chain together and do not establish physical provenance. [Proxy results](proxy_group_bootstrap.csv)

## Development nearest neighbors

A fixed random sample of 2,048 fit images and 256 exposed development queries was compared using exact dHash distance, pooled MobileNetV3 features and pooled Swin features. Cosine similarity was computed on L2-normalized features. The query accuracy is from the frozen Swin model. These sampled neighbors can miss closer images in the full fit set. Quantiles are descriptive and contain ties.

[Individual neighbors](development_neighbors.csv) · [Swin and dHash quantiles](neighbor_quantiles.csv) · [CNN neighbors](cnn_neighbors.csv) · [CNN quantiles](cnn_neighbor_quantiles.csv)

The lowest Swin cosine quartile had 95.31% accuracy and the other three had 100%. Only three query errors occurred. This small exploratory sample cannot establish a robust association or leakage.
