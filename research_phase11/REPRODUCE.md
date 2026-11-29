# Reproduce Phase 11

The archived analysis is self-contained with Python 3.12, NumPy, SciPy, and scikit-learn. Extract the share archive, and run:

```powershell
python -B research_phase11/research_code/analysis.py
```

This reproduces the three statistical ledgers from released test manifests, per-image logits, and the original frozen configuration. The seed-51 classifier and its comparators share the same image IDs. The release and exact-duplicate-filtered rows share their input predictions. Use the freeze sidecar and the artifact hash manifest for integrity checks.

In the original workspace only, the score-generation order is audit.py, perceptual.py, infer.py, compute.py, then analysis.py. The first stage decodes the official images into a local disk-backed cache. The model inference stage requires the Phase 8 model code, original Phase 10 weights and the locked CUDA environment. It checks checkpoint hashes and skips completed prediction exports on a recovery run. Run audit or inference only as part of authorized reproduction of the same frozen protocol.

The archive publishes the device-specific timing trials and measurement ledger. The original project holds the historical phase files referenced in the publication evidence catalogue. No JPEGs, model weights or pixel cache are included.
