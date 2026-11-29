"""Calculate apparent pixel widths from manually picked line-image endpoints."""
import csv
import math
from PIL import Image, ImageDraw
from inventory import ROOT, montage, write_csv

base = ROOT / "manifests/baseline_sample"
source = ROOT / "original_code/baseline/bioprinting_sample"
with (base / "stratified_sample.csv").open() as stream:
    samples = {r["image_id"][:10]: r for r in csv.DictReader(stream)}
with (base / "manual_width_landmarks.csv").open() as stream:
    annotations = list(csv.DictReader(stream))
panels = []
for row in annotations:
    sample = samples[row["image_id_prefix"]]
    row.update(image_id=sample["image_id"], domain=sample["domain"], pattern=sample["pattern"],
               extrusion_class=sample["extrusion_class"], apparent_width_px="")
    with Image.open(source / sample["relative_path"]) as opened:
        image = opened.convert("RGB")
    if row["x1"]:
        x1, y1, x2, y2 = (int(row[key]) for key in ("x1", "y1", "x2", "y2"))
        row["apparent_width_px"] = round(math.hypot(x2 - x1, y2 - y1), 1)
        draw = ImageDraw.Draw(image)
        draw.line((x1, y1, x2, y2), fill="white", width=3)
        for x, y in [(x1, y1), (x2, y2)]:
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline="black", fill="white")
    panels.append((image, f"{row['image_id_prefix']} {row['domain']} {row['extrusion_class']}\n" +
                   (f"{row['apparent_width_px']} px" if row["apparent_width_px"] else "Width withheld")))
write_csv(base / "manual_width_results.csv", annotations[0].keys(), annotations)
montage(panels, ROOT / "figures/baseline/nozzle_geometry_examples/manual_widths.jpg", columns=4, tile=224)
