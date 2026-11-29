# Frozen Swin-Tiny checkpoint

The official-test model was the standalone Swin-Tiny, seed 51, at update 7,512. [Frozen evaluation lock](../research_phase11/FINAL_TEST_LOCK.json)

- Filename: `Swin_full_51_s7512.pt`
- Size: 110,385,218 bytes
- SHA-256: `ede3049c27585dc9b59c38b76b5f085d9c6efaec6909126c406d54eab9158f03`

The stored local checkpoint matches this digest. Download availability is pending confirmation of redistribution terms for the fine-tuned derivative of TorchVision's `Swin_T_Weights.IMAGENET1K_V1`. [TorchVision pretrained weight terms](https://docs.pytorch.org/vision/main/models.html#general-information-on-pre-trained-weights)

## Run inference with an authorized local copy

From the repository root in a Python 3.12 environment with matching PyTorch and TorchVision builds plus Pillow, run:

```sh
python research_phase11/research_code/predict_image.py --checkpoint /path/to/Swin_full_51_s7512.pt image.jpg
```

The command verifies the checkpoint hash before loading, accepts a native 224 × 224 image, converts it to RGB and applies the frozen ImageNet normalization. It returns the logits and temperature-scaled probabilities in Good, Under, Over order. Add `--device cuda` for the official CUDA BF16 inference mode. The default CPU path uses float32 and can differ numerically. For official-test reproduction, use the [frozen analysis replay](reproducibility.md).
