# Extrusion classification for 3D bioprinting

Research code and evidence for classifying extrusion as good, under, or over from underside images of line and infill printing. The repository follows the study from dataset auditing and simulation through controlled architecture comparisons, model selection, and a frozen reserved-test evaluation.

## Method

1. Audit the public source archive, reconcile split membership, and quantify exact and perceptual duplicates.
2. Test simulation and geometry-supervision hypotheses, then compare spatial resolution and attention with controlled non-attention alternatives.
3. Compare pretrained ResNet18, MobileNetV3-Large, and Swin-Tiny under separately documented data and update budgets. Use validation to select horizons and independent calibration for confidence policies.
4. Freeze the standalone model and comparators before reserved-test evaluation. Replay statistics from the saved logits and split masks.

```mermaid
flowchart LR
    A["224 × 224 RGB image"] --> B["ImageNet normalization"]
    B --> C["Swin-Tiny patch embedding"]
    C --> D["Hierarchical shifted-window stages"]
    D --> E["Pooling and three-class linear head"]
    E --> F["Good / Under / Over"]
    E --> G["Frozen temperature and optional referral"]
```

![Swin-Tiny architecture](research_phase12/figures/03_swin.png)

## Data

The [Zenodo release](https://doi.org/10.5281/zenodo.13939763) contains real and synthetic printing images, with line and infill strata and nominal extrusion labels. Download and verify the archive using the [dataset instructions](docs/dataset.md). The protocols distinguish fitting, validation, calibration, exposed development evaluation, and the official reserved test.

## Results

- The frozen seed-51 Swin-Tiny achieved **95.375% accuracy** and **95.240% macro F1** on **122,380** official test images. The release includes per-image predictions, confidence intervals, and duplicate-filtering sensitivity analyses.
- The controlled small-data studies and balanced scaling studies used different sampling and exposure rules. The full mixed fit used **480,725** images, and the full real-only fit used **322,543**. Matched 50K and 100K source comparisons are indexed separately.
- The early Transformer used a 4 × 4 spatial grid and improved real-infill macro F1 across three seeds. The later matched-resolution controls did not establish an infill advantage from attention. The adaptive cascade failed its P95 latency gate, and the final frozen model was standalone Swin-Tiny.
- Nominal source labels, limited seed replication, and the lack of independent physical validation constrain interpretation.

[Results index and complete tables](docs/results-index.md) · [Frozen model and test protocol](research_phase11/FINAL_MODEL_SPECIFICATION.md) · [Confusion matrix](research_phase11/figures/official_confusion.png)

## Reproduce

Use Python 3.12. To replay the frozen statistics from tracked predictions in a disposable copy of the checkout:

```sh
python -m pip install -r requirements/replay.txt
python -B research_phase11/research_code/analysis.py
```

See [reproduction instructions](docs/reproducibility.md) for dataset preparation, earlier runs, CUDA, Blender, and the separate requirements for reproducing model inference.

## Manuscript and supplement

The [editorial research paper](paper/FINAL_REVISED_RESEARCH_PAPER.pdf) is also available as [Word](paper/FINAL_REVISED_RESEARCH_PAPER.docx) and [LaTeX](paper/FINAL_REVISED_RESEARCH_PAPER.tex). The [accompanying supplement](paper/SUPPLEMENTARY_MATERIAL.pdf), required figure and bibliography files, and checksum manifest are in [the manuscript directory](paper/README.md).

## Model availability and inference

The frozen official-test checkpoint is `Swin_full_51_s7512.pt`. Model download is pending confirmation of the upstream pretrained-weight redistribution terms. If you have an authorized local copy, follow the [checksum and inference instructions](docs/model.md) to classify a native 224 × 224 RGB image.

## Citation and provenance

Research repository maintained by **Jayshree**. See [citation metadata](CITATION.cff) and [third-party provenance](NOTICE.md).
