# Frozen Swin-Tiny checkpoint

The official-test model was the standalone Swin-Tiny, seed 51, at update 7,512. [Frozen evaluation lock](../research_phase11/FINAL_TEST_LOCK.json)

- Filename: `Swin_full_51_s7512.pt`
- Size: 110,385,218 bytes
- SHA-256: `ede3049c27585dc9b59c38b76b5f085d9c6efaec6909126c406d54eab9158f03`

The stored local checkpoint matches this digest.

## Weight provenance and private backup

The initialization was TorchVision's `Swin_T_Weights.IMAGENET1K_V1`, distributed as `swin_t-704ceda3.pth`. The local file's SHA-256, `704ceda373461b0a224fcdddd75cd2a5e9f8064512ed47adbddef7f343fd147b`, matches the [recorded training input](../research_phase8c/configs/inputs.json). [TorchVision weight definition](https://github.com/pytorch/vision/blob/main/torchvision/models/swin_transformer.py)

TorchVision's repository carries BSD-3-Clause. Its model documentation separately states that pretrained weights may carry their own terms or terms derived from the training data. The release metadata for this exact weight file identifies ImageNet-1K and the training recipe but supplies no artifact-specific license. ImageNet's noncommercial research and education terms cover access to its database and are silent on off-site storage of model weights. The bioprinting fine-tuning dataset is CC BY 4.0 for the rights granted in that dataset. [TorchVision license](https://github.com/pytorch/vision/blob/main/LICENSE) · [Pretrained weight terms](https://docs.pytorch.org/vision/main/models.html#general-information-on-pre-trained-weights) · [ImageNet access terms](https://www.image-net.org/download) · [Bioprinting dataset](https://zenodo.org/records/13939763)

The unresolved question is whether BSD-3-Clause or another grant covers storing a fine-tuned copy of this specific pretrained weight file on third-party infrastructure for access-controlled, noncommercial research backup. GitHub treats private repository contents as confidential under its terms. The checkpoint stays local pending confirmation of the applicable grant. [GitHub private repository terms](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#e-private-repositories)

## Run inference with an authorized local copy

From the repository root in a Python 3.12 environment with matching PyTorch and TorchVision builds plus Pillow, run:

```sh
python research_phase11/research_code/predict_image.py --checkpoint /path/to/Swin_full_51_s7512.pt image.jpg
```

The command verifies the checkpoint hash before loading, accepts a native 224 × 224 image, converts it to RGB and applies the frozen ImageNet normalization. It returns the logits and temperature-scaled probabilities in Good, Under, Over order. Add `--device cuda` for the official CUDA BF16 inference mode. The default CPU path uses float32 and can differ numerically. For official-test reproduction, use the [frozen analysis replay](reproducibility.md).
