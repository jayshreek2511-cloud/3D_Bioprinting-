"""FastAPI inference endpoint for the frozen Swin-Tiny model."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import torch
from torchvision.models import swin_t
from torchvision.transforms.functional import normalize, pil_to_tensor

LABELS = ("Good", "Under", "Over")
TEMPERATURE = 1.26821397
CHECKPOINT_SHA256 = "ede3049c27585dc9b59c38b76b5f085d9c6efaec6909126c406d54eab9158f03"
DEFAULT_CHECKPOINT = Path("research_phase10/checkpoints/Swin_full_51_s7512.pt")

app = FastAPI(title="BioPrint Quality Assessment API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(","),
    allow_methods=["POST"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def load_model():
    checkpoint_path = Path(os.getenv("SWIN_CHECKPOINT_PATH", DEFAULT_CHECKPOINT))
    if not checkpoint_path.is_file():
        raise HTTPException(status_code=503, detail="Frozen checkpoint is not available on this server.")

    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise HTTPException(status_code=503, detail="Checkpoint SHA-256 does not match the frozen model.")

    model = swin_t(weights=None, num_classes=len(LABELS))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    return model


@app.post("/predict")
async def predict(image: UploadFile):
    if image.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(status_code=415, detail="Use a JPG or PNG image.")

    try:
        with Image.open(image.file) as uploaded:
            if uploaded.size != (224, 224):
                raise HTTPException(status_code=422, detail="Use a native 224 × 224 image.")
            pixels = pil_to_tensor(uploaded.convert("RGB")).float().div_(255)
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=422, detail="The image could not be decoded.") from error

    normalized = normalize(
        pixels,
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225),
    )
    model = load_model()
    with torch.inference_mode():
        logits = model(normalized.unsqueeze(0))[0].float().cpu()

    probabilities = (logits / TEMPERATURE).softmax(dim=0)
    predicted_index = logits.argmax().item()
    probability_map = {
        label: float(probabilities[index]) for index, label in enumerate(LABELS)
    }
    confidence = probability_map[LABELS[predicted_index]]

    return {
        "predicted_class": LABELS[predicted_index],
        "confidence": confidence,
        "probabilities": probability_map,
        "referral_required": confidence < 0.78,
        "model": "Swin-Tiny seed 51",
        "temperature": TEMPERATURE,
    }
