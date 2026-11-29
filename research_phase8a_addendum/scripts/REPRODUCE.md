# Reproduce the addendum

From the project root with Python and NumPy 2.x, use python research_phase8a_addendum/scripts/feasibility.py to rebuild the roster using the audit and frozen historical manifests. It reads and SHA-checks only selected train-origin files. Run python research_phase8a_addendum/scripts/verify.py for the independent pairwise dHash and exact-overlap audit. Run python research_phase8a_addendum/scripts/package.py to verify and package the reports and derived manifests.

The roster uses fixed seeds 82001–82003 for fit pools and 81800–81802 for the evaluation, validation and calibration draws. Sort each fit draw by integer rank and take a prefix at the chosen budget. The ZIP contains no image data, checkpoints, evaluation predictions or training outputs. The separately authored Phase 8A A–J outputs are unchanged.
