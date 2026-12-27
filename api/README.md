# BioPrint inference API

This API serves the frozen Swin-Tiny model when its checkpoint is available.

```powershell
python -m pip install -r api/requirements.txt
$env:SWIN_CHECKPOINT_PATH = "research_phase10/checkpoints/Swin_full_51_s7512.pt"
python -m uvicorn api.main:app --reload --port 8000
```

The endpoint verifies the checkpoint SHA-256 before loading it. It returns HTTP 503 when the checkpoint is missing or invalid.
