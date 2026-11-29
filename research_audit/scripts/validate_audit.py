"""Check audit counts, output coverage, and a digest sample of extracted files."""
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import zipfile

from inventory import ROOT

base = ROOT / "manifests"
target = ROOT / "raw_data/extracted"
strata = Counter()
ids = set()
with (base / "image_manifest.csv").open() as stream:
    for row in csv.DictReader(stream):
        image_id = row["image_id"]
        assert image_id not in ids, f"Repeated ID {image_id}"
        ids.add(image_id)
        assert (row["width"], row["height"], row["channels"], row["status"]) == ("224", "224", "3", "readable")
        assert all(len(row[key]) == n for key, n in [("sha256", 64), ("decoded_sha256", 64), ("dhash", 16)])
        strata[row["domain"], row["pattern"], row["extrusion_class"], row["split"]] += 1
with (base / "dataset_counts.csv").open() as stream:
    for row in csv.DictReader(stream):
        key = tuple(row[k] for k in ("domain", "pattern", "class", "split"))
        assert strata.pop(key) == int(row["count"]), key
assert not strata and len(ids) == 610696
extraction = json.loads((ROOT / "raw_data/extraction_summary.json").read_text())
assert extraction["total_files"] == 610697
assert extraction["explicit_directories"] == 38
assert (target / ".DS_Store").stat().st_size == 6148
actual_count = 1 + sum(1 for folder in target.glob("*/*/*/*") if folder.is_dir()
                       for entry in os.scandir(folder) if entry.is_file())
assert actual_count == 610697
with (base / "stratified_sample.csv").open() as stream:
    for row in csv.DictReader(stream):
        with (target / Path(row["relative_path"])).open("rb") as image:
            assert hashlib.file_digest(image, "sha256").hexdigest() == row["sha256"]
with zipfile.ZipFile(ROOT / "research_audit_share.zip") as bundle:
    names = bundle.namelist()
    assert bundle.testzip() is None
    assert len(list(ROOT.glob("reports/*.md"))) == 11
    assert sum(name.endswith(".md") and "/reports/" in name for name in names) == 11
    assert not any(any(component in name.split("/") for component in ("raw_data", "original_code", "literature"))
                   or name.endswith(("image_manifest.csv", ".zip", ".keras", ".h5")) for name in names)
for category, expected in {"representative_contact_sheets": 12, "nozzle_geometry_examples": 12,
                           "polar_transform_examples": 12, "real_vs_synthetic_examples": 6,
                           "duplicate_examples": 36}.items():
    assert len(list((ROOT / "figures" / category).glob("*.jpg"))) == expected, category
print(f"Validated {len(ids):,} image rows, {actual_count:,} extracted files, 96 sampled extracted SHA-256 hashes,"
      f" 11 reports, representative figure counts and {len(names)} share ZIP entries")
