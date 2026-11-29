"""Render line examples at original pixel size for manual cross-section review."""
from collections import defaultdict
from io import BytesIO
import csv
from PIL import Image
from inventory import ROOT, montage

source = ROOT / "original_code/baseline/bioprinting_sample"
rows = defaultdict(list)
with (ROOT / "manifests/baseline_sample/stratified_sample.csv").open() as stream:
    for row in csv.DictReader(stream):
        if row["pattern"] == "line":
            rows[row["domain"], row["extrusion_class"]].append(row)
for domain in ("real", "synthetic"):
    items = []
    for category in ("good", "over", "under"):
        for row in rows[domain, category][:2]:
            with Image.open(source / row["relative_path"]) as image:
                items.append((image.copy(), f"{row['image_id'][:10]} {category}"))
    montage(items, ROOT / f"figures/baseline/geometry_review/{domain}_width_review.jpg", columns=2, tile=224)
