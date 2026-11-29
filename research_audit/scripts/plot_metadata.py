"""Plot decoded dimensions, aspect ratios and provenance coverage for the release."""
from collections import Counter
from fractions import Fraction
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from inventory import ROOT, UNKNOWN_FIELDS

summary = json.loads((ROOT / "manifests/inventory_summary.json").read_text())
dimensions = summary["dimensions"]
ratios = Counter()
for key, count in dimensions.items():
    width, height, channels = key.split("x")
    if width and height:
        ratio = Fraction(int(width), int(height))
        ratios[f"{ratio.numerator}:{ratio.denominator}"] += count
figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
for axis, (title, counts) in zip(axes.flat, [
    ("Decoded dimensions", dimensions),
    ("Aspect ratio", ratios),
    ("Augmentation provenance", {"In augmented folders": summary["images"],
                                 "Transformation known": 0}),
    ("Missing individual identifiers", {field.replace("_id", "").replace("_", " "): summary["images"]
                                         for field in UNKNOWN_FIELDS})]):
    axis.barh(list(counts), list(counts.values()), color="#317384")
    axis.set_title(title)
    axis.set_xlabel("Images")
figure.savefig(ROOT / "figures/dataset_distribution_plots/resolution_metadata.png", dpi=150)
