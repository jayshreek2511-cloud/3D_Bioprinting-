"""Build a manual geometry review panel from the first example in each stratum."""
import argparse
import csv

from PIL import Image

from inventory import ROOT, montage

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--scope", choices=["baseline", "release"], default="baseline")
args = parser.parse_args()
base = ROOT / "figures" / ("baseline" if args.scope == "baseline" else "")
manifest = ROOT / "manifests" / ("baseline_sample" if args.scope == "baseline" else "")
first = {}
with (manifest / "geometry_sample_measurements.csv").open() as stream:
    for row in csv.DictReader(stream):
        key = tuple(row[k] for k in ("domain", "pattern", "extrusion_class"))
        first.setdefault(key, row)
tiles = []
for key, row in first.items():
    with Image.open(base / "nozzle_geometry_examples" / ("_".join(key) + ".jpg")) as image:
        tiles.append((image.crop((0, 0, 168, 168)), f"{row['image_id'][:10]} {' '.join(key[:2])}\n{key[2]}"))
montage(tiles, base / "geometry_review/manual_review_panel.jpg")

