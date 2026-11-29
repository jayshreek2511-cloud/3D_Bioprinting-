"""Classify one native 224 × 224 image with the frozen Swin-Tiny checkpoint."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

from common import LABELS, locked, sha
from PIL import Image
import torch
from torchvision.models import swin_t
from torchvision.transforms.functional import normalize, pil_to_tensor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    entry = locked()["models"]["Swin_51"]
    if not args.checkpoint.is_file() or sha(args.checkpoint) != entry["sha256"]:
        parser.error("Checkpoint is missing or does not match the frozen SHA-256")
    if args.device == "cuda" and not (
        torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ):
        parser.error("CUDA inference requires a GPU with BF16 support")

    with Image.open(args.image) as image:
        if image.size != (224, 224):
            parser.error("Use a native 224 × 224 image")
        pixels = pil_to_tensor(image.convert("RGB")).float().div_(255)
    image = normalize(pixels, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    device_input = image.unsqueeze(0).to(args.device)

    model = swin_t(weights=None, num_classes=len(LABELS))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state"])
    model = model.to(args.device, memory_format=torch.channels_last).eval()
    precision = (
        torch.autocast("cuda", dtype=torch.bfloat16) if args.device == "cuda" else nullcontext()
    )
    with torch.inference_mode(), precision:
        logits = model(device_input)[0].float().cpu()
    probabilities = (logits / entry["temperature"]).softmax(dim=0)
    print(json.dumps({
        "prediction": LABELS[logits.argmax().item()],
        "logits": dict(zip(LABELS, logits.tolist(), strict=True)),
        "probabilities": dict(zip(LABELS, probabilities.tolist(), strict=True)),
    }, indent=2))


if __name__ == "__main__":
    main()
