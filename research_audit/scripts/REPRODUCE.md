# Reproduce the dataset audit

Run from the workspace parent that contains research_audit. Python 3.12, Git and curl are required. A network connection is required for the first two commands on source acquisition. The dataset archive is 6.51 GB. The resumable downloader can retain a full archive's worth of range chunks, and extraction expands another 6.48 GB before filesystem allocation overhead. Use a drive with at least 25 GB free for downloads, extraction and output files.

```powershell
python -m pip install -r research_audit/scripts/requirements.txt
python research_audit/scripts/acquire_sources.py
python research_audit/scripts/acquire.py --workers 12 --extract
```

The download uses explicit byte ranges, verifies response offsets, resumes partial chunks and checks the concatenated archive against Zenodo. The local audit used 24 workers after obtaining a slow serial transfer. The ZIP remains unmodified and the unpacked copy lives separately.

```powershell
$zip = 'research_audit/raw_data/archives/sub-buildplate-images.zip'
$sample = 'research_audit/original_code/baseline/bioprinting_sample'
python research_audit/scripts/archive_index.py $zip
python research_audit/scripts/plot_counts.py
python research_audit/scripts/jpeg_metadata.py
python research_audit/scripts/inventory.py $zip --scope release --near none
python research_audit/scripts/plot_metadata.py
python research_audit/scripts/release_near.py
python research_audit/scripts/release_exact_details.py
python research_audit/scripts/appearance_release.py
python research_audit/scripts/sample_analysis.py $zip --scope release
python research_audit/scripts/inventory.py $sample --scope baseline
python research_audit/scripts/sample_analysis.py $sample --scope baseline
python research_audit/scripts/review_panel.py
python research_audit/scripts/review_panel.py --scope release
python research_audit/scripts/width_review_panel.py
python research_audit/scripts/manual_widths.py
python research_audit/scripts/merge_geometry.py
python research_audit/scripts/baseline_metrics.py
python research_audit/scripts/compare_membership.py
python research_audit/scripts/inspect_scene.py
python research_audit/scripts/published_metrics.py
python research_audit/scripts/assemble_summary.py
python research_audit/scripts/validate_audit.py
```

The manual review and endpoints CSVs record qualitative judgments and source-image pixel coordinates. The scripts reproduce overlays and calculations from those inputs. No TensorFlow, Blender execution or model training is required.

To reproduce only the release directory count before a full download, run these commands.

```powershell
python research_audit/scripts/acquire.py --directory-only
python research_audit/scripts/archive_index.py research_audit/raw_data/archives/directory-range.bin
```

Figures are saved under figures. Full image rows remain in manifests/image_manifest.csv locally and the share ZIP carries summary manifests. No run-independent split file is issued because scene and printing-run provenance are unavailable.





