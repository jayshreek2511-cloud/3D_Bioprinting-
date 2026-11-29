"""Validate pilot evidence and build the lightweight share archive."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "manifests"
AUDIT = ROOT.parent / "research_audit"


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def json_file(name):
    return json.loads((M / (name + ".json")).read_text())


source = next((AUDIT / "original_code/extracted").rglob("sim.blend"))
assert hashlib.sha256(source.read_bytes()).hexdigest() == hashlib.sha256(
    (ROOT / "simulation/working.blend").read_bytes()).hexdigest()
assert len(list((ROOT / "reports").glob("*.md"))) == 10
key = rows(M / "annotation_key.csv")
assert len(key) == len({r["blind_id"] for r in key}) == 240
assert len(list((ROOT/"annotations/images").glob("*.jpg"))) == 240
for form,n in [("primary_reviewer",240),("independent_A",48),("independent_B",48)]:
    sheet = rows(ROOT/"annotations"/(form+".csv"))
    assert len(sheet)==n and all(not v for row in sheet for k,v in row.items() if k!="blind_id")
assert json_file("frame_alignment")["disagreements"] == 9
paired = json_file("paired_data")
assert len({r["image_id"] for r in paired}) == len(paired)
assert sum(r["validation_status"] == "excluded: domain cage fallback" for r in paired)==1
by_id = {r["image_id"]:r for r in paired}
ref = by_id["extended_scale-3-f01-f96-r50"]
for row in paired:
    assert (ROOT/row["output_image_path"]).stat().st_size > 0
    if row["mask_available"]:
        assert (ROOT/row["mask_path"]).is_file() and (ROOT/row["depth_path"]).is_file()
for method in ("light-intensity","light-direction","material-color","material-roughness"):
    row = by_id["extended_"+method]
    assert row["geometry_sha256"] == ref["geometry_sha256"] and row["same_mask_and_depth_as_reference"]
for mode in ("smoke","extended","transition","controls","eevee","infill"):
    assert json_file(mode+"_process")["exit_code"] == 0
for level in ("2","4"):
    assert by_id[f"extended_scale-{level}-f01-f96-r50"]["geometry_sha256"] ==            by_id[f"controls_scale-{level}-f01-f96-r50"]["geometry_sha256"]

preview_ids = {"scale-2-f01-f24-r32", "eevee_scale-3-f01-f96-r50",
               "extended_scale-2-f01-f96-r50", "extended_scale-3-f01-f96-r50",
               "extended_scale-4-f01-f96-r50", "extended_light-intensity",
               "extended_light-direction", "extended_material-color",
               "extended_camera-focal", "extended_camera-shift",
               "transition_f47", "transition_f52", "transition_f80", "infill_f365"}
preview_paths = set()
for row in paired:
    if row["image_id"] in preview_ids:
        for key in ("output_image_path", "mask_path", "depth_path"):
            if row.get(key):
                preview_paths.add(ROOT / row[key])
(M / "share_preview_index.json").write_text(json.dumps(sorted(p.relative_to(ROOT).as_posix() for p in preview_paths),indent=2))
files = [ROOT/"PILOT_PROGRESS.md", *ROOT.glob("reports/*.md"), *ROOT.glob("scripts/*.py"),
         *ROOT.glob("scripts/*.ps1"), *ROOT.glob("scripts/*.md"), *ROOT.glob("manifests/*.json"),
         *ROOT.glob("manifests/*.csv"), *ROOT.glob("figures/*.*"), *preview_paths, *ROOT.glob("annotations/*.md"),
         *ROOT.glob("annotations/*.csv")]
files = sorted(path for path in files if path.is_file())
out = ROOT/"research_pilots_share.zip"
temp = out.with_suffix(".assembling")
with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as archive:
    for path in files:
        archive.write(path,Path("research_pilots")/path.relative_to(ROOT))
with zipfile.ZipFile(temp) as archive:
    assert archive.testzip() is None
    assert not any("/simulation/" in name or "/annotations/images/" in name for name in archive.namelist())
temp.replace(out)
print(f"Validated {len(paired)} image records, 240 blind files, two 48-case templates,")
print(f"10 reports, and {len(files)} share entries ({out.stat().st_size:,} bytes).")
