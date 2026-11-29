# Reproduce the pilots

Run from the parent containing research_audit and research_pilots. Python 3.12.10, OpenCV 5.1.0, NumPy 2.5.4, Matplotlib 3.11.2, Pillow 13.0.0 and Blender 5.2.3 were used. OpenCV was reused from the audit. For a clean Python environment, install the dependencies pinned in research_audit/scripts/requirements.txt.

```powershell
$env:PYTHONPATH = 'research_audit/.deps'
$source = Get-ChildItem research_audit/original_code/extracted -Recurse -Filter sim.blend | Select-Object -First 1
Copy-Item -LiteralPath $source.FullName -Destination research_pilots/simulation/working.blend
python research_pilots/scripts/provenance_pilot.py
pwsh -NoProfile -File research_pilots/scripts/run_blender.ps1 -Run smoke
pwsh -NoProfile -File research_pilots/scripts/run_blender.ps1 -Run extended
pwsh -NoProfile -File research_pilots/scripts/run_blender.ps1 -Run eevee
pwsh -NoProfile -File research_pilots/scripts/run_blender.ps1 -Run transition
pwsh -NoProfile -File research_pilots/scripts/run_blender.ps1 -Run controls
pwsh -NoProfile -File research_pilots/scripts/run_blender.ps1 -Run infill
python research_pilots/scripts/simulation_analysis.py
python research_pilots/scripts/duplicate_pilot.py
python research_pilots/scripts/annotation_pilot.py
python research_pilots/scripts/package_pilots.py
```

The PowerShell wrapper accepts -BlenderPath if installed elsewhere. It captures elapsed process time and samples peak working-set bytes every 100 ms. Blender operators free successful caches. Any nonempty cache left after a failed run is preserved, with a rerun requiring a fresh cache directory. The JPEG annotation packet is regenerated deterministically. Keep real reviewer outputs in separate files.

The share bundle references the source archive and audit tree, and carries the comparison panels, selected individual renders and buffers, all result manifests, blank forms, and executable scripts. Original source files, the 240 reviewer JPGs, the working Blender file, simulation caches and the Blender installation stay local.

The share_preview_index manifest identifies bundled individual renders and buffers. The working tree retains all 56 image files.
